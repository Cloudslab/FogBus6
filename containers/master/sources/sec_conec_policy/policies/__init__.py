"""Researcher policy drop-in directory.

Drop ``<name>.py`` here, subclass ``SchedulerPolicy``, decorate with
``@register_scheduler('<name>')``, then set ``MASTER_SCHEDULER_NAME=<name>``.
The file is auto-discovered by the registry on first lookup.
"""
