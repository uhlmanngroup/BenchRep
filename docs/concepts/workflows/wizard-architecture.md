# Wizard implementation

The wizard is a Dash application that connects an interactive editor to BenchRep's schemas, registries, and resolvers. Its central design choice is to keep the **unfinished draft** separate from the **validated configuration**. Users can therefore work through incomplete or invalid settings without losing their edits.

[Configuration wizards](wizards.md) explains how to use the editor. This page covers the main implementation boundaries and where to look when changing its behavior.

## One shared editor, workflow-specific rules

The app factories in [`gui/train.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/train.py), [`gui/predict.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/predict.py), and [`gui/evaluate.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/evaluate.py) prepare the workflow context and connect it to `build_workflow_app()`, the shared form engine. Layouts, controls, and most callbacks are defined in Python using Dash and Dash Mantine Components; client-side JavaScript handles interactions such as focus, scrolling, and graph navigation.

An `EditorSpec` describes a field's structure from its Pydantic annotation and metadata. The shared renderer uses it to create scalar controls, nested groups, and editable lists or mappings. Open-ended values, such as arbitrary parameter dictionaries, use JSON editing. A `SectionSpec` connects a section to its editor type, documentation, suggestions, and additional checks. Some sections also use adapters where the editor's layout differs from the configuration's structure.

Generic editing behavior belongs in [`gui/shared`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/shared). Section selection, family-specific behavior, and contextual suggestions belong in [`gui/rules`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/rules). Adding a field to an existing schema-backed section usually needs no new control code; adding a section requires a corresponding section declaration in the workflow rules.

## Keep the draft independent of the visible form

Only the active section's editor is mounted in the page. All sections retain their state in browser-side `dcc.Store` components, and Python callbacks collect edits before switching sections. The draft therefore does not depend on keeping every control visible or mounted.

Each field's editor node holds its value, a stable identifier, and a mode: `omit`, `null`, `empty`, or `value`. This preserves the distinctions described in [Configuration semantics](configuration.md#omitted-null-and-empty-are-different-inputs). Identifiers remain stable when list entries move or mapping keys change, and switching between alternative types retains the edits made in each branch.

`collect_node()` converts this state into authored data and collection errors. Validation reports problems without replacing the draft with Pydantic's coerced output. For example, malformed JSON remains available for correction, and unexpected fields remain visible for removal. State and collection live in [`state.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/shared/state.py); form updates and section switching live in [`forms.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/shared/forms.py).

## Use context to guide editing

Local checks validate editable section values and apply the relevant workflow rules. Errors retain their field paths so they can appear beside the affected controls and contribute to the sidebar status. These checks provide feedback while editing; the complete workflow is validated during review.

Workflow context adds information that field types alone cannot supply. Runtime overrides determine which construction settings are bypassed, while supplied `config_components` become read-only sections. `PredictionSourceContext` reads the training manifest to explain inherited settings and suggest compatible choices. `EvaluationSourceContext` inspects source metadata, such as observation column and representation names, without loading the image or representation arrays. These source previews guide editing without silently copying inherited values into the authored draft.

The Documentation panel also reuses backend information. [`layout.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/shared/layout.py) calls the schema and registry discovery helpers to show field descriptions, component aliases, constructors, and contracts. Changes to that information should originate in the schemas or registered implementations rather than a separate wizard-only description.

## Review and save a checked configuration

**Check configuration** sends the authored mapping to a `ReviewSession` held in the Python process. Workflow-specific adapters call the same parsers and resolvers used by the entrypoints, supplying the appropriate family and override context. Resolution operates on a copy of the parsed config, preserving both the authored choices and the validated config that will be returned to the caller.

Review also checks known feature dependencies and export destinations. For Composite models, it can render a graph from the resolved specification without constructing the model. These checks do not execute the workflow; runtime components and actual data still need to be checked when it runs.

The session retains the checked draft, parsed config, resolved run specification, and report. It also records a fingerprint of the draft and export settings. Saving compares the current inputs with that fingerprint on the server, so an enabled browser button alone cannot authorize an outdated save. Prediction and evaluation also check source changes: both track manifest contents, and evaluation additionally tracks artifact file metadata. This guards against changes between review and saving, without guaranteeing that every external input will remain unchanged afterwards.

The authored and resolved YAML files are written without overwriting existing files. If saving the second file fails, the first is removed. Review results and save decisions are managed together in [`review.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/shared/review.py).

## Return to the calling Python process

[`configure_workflow()`][benchrep.configure_workflow] starts the local web server in a worker thread and waits for the review session's completion event. Saving or cancelling signals that event; the launcher shuts down the server and returns a [`ConfiguredWorkflow`][benchrep.gui.shared.results.ConfiguredWorkflow] or `None`. Closing the browser tab alone does not finish the session. Server startup and shutdown are handled in [`gui/__init__.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/gui/__init__.py).

Runtime model and datamodule overrides remain Python objects in that process. They are retained in the returned overrides object, alongside any manifest-path overrides. Section replacements have already been incorporated into the config, so the returned copy has `config_components=None`; the original overrides object is unchanged. The browser carries editable configuration data, not the live runtime objects.

The returned `config` is validated but unresolved. Passing it and the returned overrides to an entrypoint starts the normal [workflow implementation](workflow-anatomy.md), including resolution again in the execution environment.

Tests under [`tests/gui`](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/gui) cover state preservation, workflow-specific rules, review and saving, and browser interactions. Changes to shared editing behavior should be checked across all three workflows.
