"""Roblox-style renderer with real sun shadows (shadow map + soft PCF).

Outdoors, everything (buildings, trees, characters) casts shadows from the sun or moon.
Indoors, only characters and props cast shadows (the room's ceiling would otherwise shade the whole set).
"""
import numpy as np
import moderngl

from mcengine.geometry import perspective, look_at
from mcengine.renderer import Renderer, SKY_VS, SKY_FS, PART_VS, PART_FS, post_process  # noqa: F401
from . import textures as tx

MAIN_VS = """
#version 330
uniform mat4 vp; uniform mat4 light_vp;
in vec3 in_pos; in vec2 in_uv; in vec3 in_norm;
in float in_ao; in float in_flash; in float in_alpha; in float in_emis;
out vec2 uv; out vec3 norm; out float ao; out float flash; out float alpha; out float emis; out vec3 wpos; out vec4 lpos;
void main(){
    wpos = in_pos; uv = in_uv; norm = in_norm; ao = in_ao; flash = in_flash; alpha = in_alpha; emis = in_emis;
    lpos = light_vp * vec4(in_pos, 1.0);
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""
MAIN_FS = """
#version 330
uniform sampler2D atlas; uniform sampler2D shadow_map;
uniform vec3 cam; uniform vec3 sun_dir; uniform vec3 sun_col; uniform vec3 amb_col;
uniform vec3 fog_col; uniform float fog_start; uniform float fog_end;
uniform vec3 flash_col; uniform float exposure; uniform float sun_power;
uniform float shadow_strength; uniform float texel;
uniform vec3 sky_amb; uniform vec3 gnd_amb; uniform float amb_gain; uniform vec3 rim_col; uniform float rim_gain;
in vec2 uv; in vec3 norm; in float ao; in float flash; in float alpha; in float emis; in vec3 wpos; in vec4 lpos;
out vec4 frag;
float shadow(vec3 n){
    vec3 p = lpos.xyz / lpos.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    float ndl = max(dot(n, sun_dir), 0.0);
    float bias = max(0.0025 * (1.0 - ndl), 0.0008);
    float lit = 0.0;
    for (int x = -2; x <= 2; x++)
        for (int y = -2; y <= 2; y++) {
            float d = texture(shadow_map, p.xy + vec2(x, y) * texel).r;
            lit += (p.z - bias > d) ? 0.0 : 1.0;
        }
    return lit / 25.0;
}
void main(){
    vec4 t = texture(atlas, uv);
    if (t.a * alpha < 0.04) discard;
    vec3 n = normalize(norm);
    vec3 v = normalize(cam - wpos);
    float ndl = dot(n, sun_dir);
    float s = mix(1.0, shadow(n), shadow_strength);
    // stylised 'animated film' lighting: soft wrapped sun, sky/ground hemisphere ambient, cool shadows, rim
    float wrap = clamp((ndl + 0.35) / 1.35, 0.0, 1.0);
    float lit = wrap * s;
    vec3 hemi = mix(gnd_amb, sky_amb, n.y * 0.5 + 0.5);
    vec3 shade_tint = mix(vec3(0.62, 0.70, 0.95), vec3(1.0), lit);       // shadows lean blue, never grey
    vec3 light = hemi * amb_gain * shade_tint + sun_col * lit * sun_power * 1.55;
    vec3 col = t.rgb * light * mix(1.0, ao, 0.85) * exposure;
    vec3 h = normalize(v + sun_dir);
    col += sun_col * pow(max(dot(n, h), 0.0), 48.0) * 0.18 * s;          // plastic sheen
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    col += rim_col * rim * rim_gain * (0.35 + 0.65 * s);                 // bright edge light separates shapes
    col = mix(col, t.rgb * 1.25, emis);
    col = mix(col, flash_col, clamp(flash, 0.0, 1.0));
    // filmic shoulder so highlights roll off instead of clipping to flat white
    col = col / (1.0 + max(col - 0.85, 0.0) * 0.9);
    float d = length(wpos - cam);
    float f = clamp((d - fog_start) / max(fog_end - fog_start, 1.0), 0.0, 1.0);
    col = mix(col, fog_col, f * f * (3.0 - 2.0 * f));
    frag = vec4(col, t.a * alpha);
}
"""
DEPTH_VS = """
#version 330
uniform mat4 light_vp;
in vec3 in_pos;
void main(){ gl_Position = light_vp * vec4(in_pos, 1.0); }
"""
DEPTH_FS = """
#version 330
void main(){ }
"""
SHADOW_PX = 2048
ROUND_PART_VS = """
#version 330
uniform mat4 vp; uniform vec3 cam_right; uniform vec3 cam_up;
in vec2 in_corner; in vec3 i_pos; in float i_size; in vec4 i_col;
out vec4 col; out vec3 wpos; out vec2 cuv;
void main(){
    vec3 p = i_pos + (cam_right * in_corner.x + cam_up * in_corner.y) * i_size * 2.0;
    wpos = p; col = i_col; cuv = in_corner * 2.0;
    gl_Position = vp * vec4(p, 1.0);
}
"""
ROUND_PART_FS = """
#version 330
uniform vec3 cam; uniform vec3 fog_col; uniform float fog_start; uniform float fog_end;
in vec4 col; in vec3 wpos; in vec2 cuv; out vec4 frag;
void main(){
    float r = length(cuv);
    if (r > 1.0) discard;
    float core = smoothstep(0.55, 0.0, r);          // bright soft centre
    float halo = pow(1.0 - r, 2.0) * 0.6;           // glow falloff
    float a = clamp(core + halo, 0.0, 1.0);
    float d = length(wpos - cam);
    float f = clamp((d - fog_start) / max(fog_end - fog_start, 1.0), 0.0, 1.0);
    vec3 c = mix(col.rgb, vec3(1.0), core * 0.6);
    frag = vec4(mix(c, fog_col, f * 0.8), col.a * a * (1.0 - f * 0.5));
}
"""


def ortho(half, near, far):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = 1.0 / half
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


class ShadowRenderer(Renderer):
    def __init__(self, width, height, samples=4):
        super().__init__(width, height, samples)
        ctx = self.ctx
        atlas = tx.get_atlas()
        self.tex.release()
        self.tex = ctx.texture((tx.ATLAS_PX, tx.ATLAS_PX), 4, atlas.tobytes())
        self.tex.build_mipmaps(0, 4)
        self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.prog = ctx.program(vertex_shader=MAIN_VS, fragment_shader=MAIN_FS)
        self.depth_prog = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.part = ctx.program(vertex_shader=ROUND_PART_VS, fragment_shader=ROUND_PART_FS)   # soft round glow
        self.shadow_tex = ctx.depth_texture((SHADOW_PX, SHADOW_PX))
        self.shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_tex.compare_func = ''           # read raw depth; we compare in the shader
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self._depth_vaos = {}
        self.dof_w, self.dof_h = width // 2, height // 2
        self.cam_depth = ctx.depth_texture((self.dof_w, self.dof_h))
        self.cam_depth.compare_func = ''
        self.cam_fbo = ctx.framebuffer(depth_attachment=self.cam_depth)

    def _depth_vao(self, buf):
        return self.ctx.vertex_array(self.depth_prog, [(buf, "3f 36x", "in_pos")])

    def _shadow_pass(self, fs, light_vp):
        ctx = self.ctx
        self.shadow_fbo.use()
        ctx.viewport = (0, 0, SHADOW_PX, SHADOW_PX)
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.depth_prog["light_vp"].write(light_vp.T.astype(np.float32).tobytes())
        if fs.get("shadow_static", True):
            for key in fs.get("static", []):
                m = self.static.get(key)
                if not m:
                    continue
                if key not in self._depth_vaos:
                    self._depth_vaos[key] = self._depth_vao(m[0])
                self._depth_vaos[key].render(moderngl.TRIANGLES)
        dyn = fs.get("dynamic")
        if dyn is not None and len(dyn):
            buf = ctx.buffer(np.ascontiguousarray(dyn, np.float32).tobytes())
            vao = self._depth_vao(buf)
            vao.render(moderngl.TRIANGLES)
            vao.release(); buf.release()
        ctx.enable(moderngl.BLEND)

    def render(self, fs):
        ctx = self.ctx
        cam = fs["camera"]
        eye = np.array(cam["eye"], np.float32)
        tgt = np.array(cam["target"], np.float32)
        view = look_at(eye, tgt, roll=cam.get("roll", 0.0))
        proj = perspective(cam.get("fov", 60), self.w / self.h, cam.get("near", 0.05), cam.get("far", 900))
        vp = proj @ view
        sky, light, fog = fs["sky"], fs["light"], fs["fog"]
        ld = np.array(light["dir"], np.float32); ld /= np.linalg.norm(ld)

        # ---- shadow map around what the camera looks at
        half = float(np.clip(np.linalg.norm(tgt - eye) * 1.1 + 9.0, 14.0, 46.0))
        centre = tgt + (tgt - eye) * 0.25
        centre[1] = min(centre[1], 3.0)
        lview = look_at(centre + ld * 120.0, centre)
        light_vp = ortho(half, 1.0, 260.0) @ lview
        strength = fs.get("shadow_strength", 0.75)
        if strength > 0:
            self._shadow_pass(fs, light_vp)

        # ---- main pass
        self.fbo_ms.use()
        ctx.viewport = (0, 0, self.w, self.h)
        ctx.clear(*sky["horizon"], 1.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        s = self.sky
        s["inv_vp"].write(np.linalg.inv(vp).T.astype(np.float32).tobytes())
        for k in ("zenith", "horizon", "below"):
            s[k].value = tuple(sky[k])
        sun = np.array(sky["sun_dir"], np.float32); sun /= np.linalg.norm(sun)
        s["sun_dir"].value = tuple(sun)
        s["moon_dir"].value = tuple(-sun)
        s["stars"].value = sky.get("stars", 0.0)
        s["sun_vis"].value = sky.get("sun_vis", 1.0)
        s["moon_vis"].value = sky.get("moon_vis", 0.0)
        s["sun_size"].value = sky.get("sun_size", 0.07)
        s["halo"].value = sky.get("halo", 0.0)
        s["halo_col"].value = tuple(sky.get("halo_col", (1.0, 0.6, 0.3)))
        s["clouds"].value = sky.get("clouds", 0.0)
        s["cloud_lit"].value = tuple(sky.get("cloud_lit", (1.0, 0.7, 0.45)))
        s["cloud_dark"].value = tuple(sky.get("cloud_dark", (0.45, 0.3, 0.6)))
        self.sky_vao.render(moderngl.TRIANGLES)

        ctx.enable(moderngl.DEPTH_TEST)
        p = self.prog
        p["vp"].write(vp.T.astype(np.float32).tobytes())
        p["light_vp"].write(light_vp.T.astype(np.float32).tobytes())
        p["cam"].value = tuple(eye)
        p["sun_dir"].value = tuple(ld)
        p["sun_col"].value = tuple(light["sun"])
        if "amb_col" in p:
            p["amb_col"].value = tuple(light["ambient"])
        p["exposure"].value = light.get("exposure", 1.0)
        amb = np.array(light["ambient"], np.float32)
        zen = np.array(sky["zenith"], np.float32)
        p["sky_amb"].value = tuple(np.clip(amb * 0.55 + zen * 0.55, 0, 2))
        p["gnd_amb"].value = tuple(np.clip(amb * 0.75 * np.array(light.get("bounce", (1.05, 0.92, 0.78)), np.float32), 0, 2))
        p["amb_gain"].value = float(light.get("amb_gain", 0.8 if fs.get("indoor") else 0.6))
        p["rim_col"].value = tuple(light.get("rim", np.clip(np.array(light["sun"], np.float32) * 0.6 + zen * 0.4, 0, 1)))
        p["rim_gain"].value = float(light.get("rim_gain", 0.28))
        p["sun_power"].value = light.get("sun_power", 0.55)
        p["shadow_strength"].value = float(strength)
        p["texel"].value = 1.0 / SHADOW_PX * 1.2
        for prog in (p, self.part):
            prog["fog_col"].value = tuple(fog["color"])
            prog["fog_start"].value = fog["start"]
            prog["fog_end"].value = fog["end"]
        p["flash_col"].value = tuple(fs.get("flash_col", (1, 1, 1)))
        p["atlas"].value = 0
        p["shadow_map"].value = 1
        self.tex.use(0)
        self.shadow_tex.use(1)
        ctx.depth_mask = True
        for key in fs.get("static", []):
            m = self.static.get(key)
            if m:
                m[1].render(moderngl.TRIANGLES)
        self._draw_verts(fs.get("dynamic"))

        right = view[0, :3]; up = view[1, :3]
        self.part["vp"].write(vp.T.astype(np.float32).tobytes())
        self.part["cam"].value = tuple(eye)
        self.part["cam_right"].value = tuple(right)
        self.part["cam_up"].value = tuple(up)
        ctx.depth_mask = False
        self._draw_particles(fs.get("particles"), additive=False)
        for key in fs.get("static_trans", []):
            m = self.static.get(key)
            if m:
                m[1].render(moderngl.TRIANGLES)
        self._draw_verts(fs.get("dynamic_trans"))
        self._draw_particles(fs.get("particles_add"), additive=True)
        ctx.depth_mask = True

        ctx.copy_framebuffer(self.fbo, self.fbo_ms)
        raw = self.fbo.read(components=3)
        img = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)[::-1]
        dof = float(fs.get("dof", 0.0))
        ao = float(fs.get("ssao", 1.0))
        if dof > 0.01 or ao > 0.01:
            lin, skym = self._cam_depth(fs, vp, cam)
            if ao > 0.01:
                img = self._ambient_occlusion(img, lin, skym, ao)
            if dof > 0.01:
                img = self._depth_of_field(fs, vp, eye, tgt, cam, img, dof, lin)
        return post_process(img, dict(fs.get("post", {})))

    def _cam_depth(self, fs, vp, cam):
        """Linear eye depth of the opaque scene at reduced size (shared by AO and depth of field)."""
        ctx = self.ctx
        self.cam_fbo.use()
        ctx.viewport = (0, 0, self.dof_w, self.dof_h)
        self.cam_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.depth_prog["light_vp"].write(vp.T.astype(np.float32).tobytes())
        for key in fs.get("static", []):
            m = self.static.get(key)
            if m:
                if key not in self._depth_vaos:
                    self._depth_vaos[key] = self._depth_vao(m[0])
                self._depth_vaos[key].render(moderngl.TRIANGLES)
        dyn = fs.get("dynamic")
        if dyn is not None and len(dyn):
            buf = ctx.buffer(np.ascontiguousarray(dyn, np.float32).tobytes())
            vao = self._depth_vao(buf)
            vao.render(moderngl.TRIANGLES)
            vao.release(); buf.release()
        ctx.enable(moderngl.BLEND)
        d = np.frombuffer(self.cam_depth.read(), np.float32).reshape(self.dof_h, self.dof_w)[::-1]
        n, f = cam.get("near", 0.1), cam.get("far", 500.0)
        return 2 * n * f / (f + n - (2 * d - 1) * (f - n)), d >= 0.99999

    def _ambient_occlusion(self, img, lin, sky, amount):
        """Screen-space contact shading (depth unsharp-mask): dark creases where objects meet floors and walls."""
        import cv2
        lin = cv2.resize(lin.astype(np.float32), (self.dof_w // 2, self.dof_h // 2), interpolation=cv2.INTER_NEAREST)
        sky = cv2.resize(sky.astype(np.uint8), (self.dof_w // 2, self.dof_h // 2), interpolation=cv2.INTER_NEAREST) > 0
        h, w = lin.shape
        occ_sum = np.zeros_like(lin)
        cnt = 0
        for r in (5, 12, 24):
            rr = max(1, int(r * w / 540))
            for ang in range(0, 360, 45):
                dx = int(round(np.cos(np.radians(ang + r * 7)) * rr)); dy = int(round(np.sin(np.radians(ang + r * 7)) * rr))
                nb = np.roll(lin, (dy, dx), axis=(0, 1))
                rel = (lin - nb) / (lin + 1e-3)
                # a neighbour a little in front occludes; one far in front is a different object (range check)
                occ_sum += np.clip(rel / 0.05, 0, 1) * np.clip((0.35 - rel) / 0.15, 0, 1)
                cnt += 1
        out = occ_sum / cnt
        occ = np.clip(1.0 - out * 1.3 * amount, 0.5, 1.0)
        occ[sky] = 1.0
        occ = cv2.resize(cv2.GaussianBlur(occ, (0, 0), 1.2), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        lut = np.arange(256, dtype=np.float32)
        res = img.astype(np.float32) * occ[..., None]
        res[..., 2] += (1 - occ) * 10.0        # a touch of blue in the creases, like bounced skylight
        return np.clip(res, 0, 255).astype(np.uint8)

    def _depth_of_field(self, fs, vp, eye, tgt, cam, img, amount, lin=None):
        """Blur what is far from the focus distance (the camera target), like a phone portrait shot."""
        from PIL import Image, ImageFilter
        if lin is None:
            lin, _ = self._cam_depth(fs, vp, cam)
        focus = float(np.linalg.norm(tgt - eye))
        coc = np.clip((lin - focus * 1.25) / (focus * 1.4 + 2.0), 0, 1) * amount       # blur only behind focus
        mask = Image.fromarray((coc * 255).astype(np.uint8)).resize((self.w, self.h), Image.BILINEAR)
        mask = mask.filter(ImageFilter.GaussianBlur(4))
        src = Image.fromarray(img)
        small = src.resize((self.w // 3, self.h // 3), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3.2))
        blur = small.resize((self.w, self.h), Image.BILINEAR)
        return np.asarray(Image.composite(blur, src, mask))
