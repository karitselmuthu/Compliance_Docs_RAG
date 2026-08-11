# Langflow Flow Exports

This folder is where you export flow JSON from the Langflow UI
(`localhost:7860` → flow menu → Export). It's empty until you actually build
a flow there — flow JSON isn't something to hand-write, see
`docs/LANGFLOW_SETUP.md` for the Python snippets to paste into each flow's
components.

Expected files once built:

```
compliance_ingestion.json
compliance_generation.json
compliance_api_wrapper.json      # optional
compliance_with_memory.json      # optional — Flow 5 isn't implemented yet, see LANGFLOW_SETUP.md
```

(`compliance_retrieval.json` from the original plan is skipped — retrieval
isn't a separate Langflow flow in this build, see the Flow 2 note in
LANGFLOW_SETUP.md for why and how to add it if you need it.)
