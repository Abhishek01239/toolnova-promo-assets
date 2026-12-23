def scene(job):
    if job["brief"]["plot"]=="sandbox":
        from gameplay.sandbox import Sandbox; return Sandbox(job)
    from gameplay.escape import Escape; return Escape(job)
