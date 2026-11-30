"""Task-specific integrations of agents with PerfRace."""

AGENT_IMPORT_PATHS = {
    "pi": "agents.pi.agent:PiAgent",
    "terminus-boxbox": "perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
    "terminus-frozen": "perfrace.installed.terminus_frozen:TerminusFrozenAgent",
}
