# ERA-PLAN
ERA-Plan is an evidence-grounded retrieval-augmented planner for embodied task execution in EB-Habitat. It converts successful historical trajectories into transition evidence, grounds retrieved candidates against the current instruction and partial observation, assembles a compact dependency-ordered evidence set, and supplies it to a frozen vision-language planner.

## Method

```text
instruction + current RGB observation
  -> structured task query
  -> semantic transition retrieval
  -> exact role binding and structural validation
  -> two-head evidence grounding
       relevance
       ternary compatibility (compatible / unknown / incompatible)
  -> deterministic goal and bridge support
  -> constraint-based evidence assembly
  -> dependency ordering
  -> frozen VLM action-ID selection
  -> official Habitat action dispatch
```

The evidence grounding network uses a frozen sentence encoder and predicts procedural relevance and repair-compatible transferability. Missing observations remain unknown; only structurally valid candidates predicted as incompatible under the frozen decision rule are rejected. Goal and bridge support are deterministic and are not produced by a learned support head.

The planner operates over the official EB-Habitat high-level vocabulary:

```text
Navigate / Pick / Place / Open / Close
```

Official action names and entity identifiers are preserved at the execution boundary. Internal normalized symbols are converted back only through explicit mappings built from the official vocabulary; missing or ambiguous mappings are rejected rather than guessed.

## Source layout

```text
src/era_plan/
  schema.py                    typed predicates, roles, transitions, queries
  memory.py                    provenance-aware transition memory
  retriever.py                 semantic transition retrieval
  structural.py                deterministic role and schema validation
  grounding.py                 two-head evidence grounding network
  compatibility_decision.py    shared compatibility decision rule
  repair.py                    bounded producer/repair closure
  goal_support.py              direct and completion support proofs
  assembler.py                 constraint-based evidence assembly and ordering
  eb_habitat.py                Language Rearrangement memory/data adapter
  eb_observation_adapter.py    planner-visible observation adapter
  eb_query_grounding.py        structured query construction
  eb_era_planner.py            closed-loop ERA orchestration
  qwen_planner_service.py      frozen VLM action-ID selection
  official_actions.py          exact official action mapping
  eb_executor_adapter.py       benchmark-facing execution adapter
  ipc.py                       planner/environment process contract
```

## Installation

```bash
python -m pip install -e .
```

Runtime environments must provide PyTorch, Transformers, Sentence Transformers, NumPy, Pillow, and the EB-Habitat/EmbodiedBench dependencies. Model weights, datasets, transition memories, checkpoints, simulator assets, experiment outputs, and credentials are intentionally excluded.

## Planner configuration

The VLM path and loading parameters are external configuration. The method does not download or silently substitute a model. A configuration may specify `model_path`, `dtype`, `device_map`, context limits, and optional device memory limits. Model-family adapters validate the requested checkpoint and processor before inference.

The planner emits one action ID from the supplied candidate list. The ID is mapped back to the exact official action string before dispatch. Decoding, prompt text, evidence budget, checkpoint, and thresholds should be frozen by the experiment protocol outside this source distribution.

## Scope

This archive contains the current EB-Habitat method core recovered from the code used on the active experiment host. It excludes legacy benchmark integrations, historical experiment methods, baseline implementations, orchestration scripts, tests, generated results, and model/data artifacts.
