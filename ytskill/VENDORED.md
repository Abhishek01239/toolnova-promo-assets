# Vendored: youtube-agent-skill

Copied from https://github.com/Jakeschincariol/youtube-agent-skill (MIT, see LICENSE) on 2026-11-30
so the channel tasks don't have to download it on every run.

Use it from the engine checkout, e.g.:
- `python3 ytskill/skills/yt-script/hookscore.py hooks.txt`
- `python3 ytskill/skills/yt-package/title.py titles.txt`
- `python3 ytskill/skills/yt-viral/swipe.py collected.json --min 3.0 --json`
- install as Claude skills: `mkdir -p ~/.claude/skills && cp -r ytskill/skills/yt-* ~/.claude/skills/`

To refresh: replace this folder with a new copy of the upstream repo (keep LICENSE).
