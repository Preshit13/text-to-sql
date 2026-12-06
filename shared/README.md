# shared/

Pipeline components that any approach can add on top of its model:

| Component | What it does | Owner |
|-----------|--------------|-------|
| **Retrieval** | Finds relevant tables and similar few-shot examples for a question. | Preshit |
| **Self-correction loop** | Runs the generated SQL, catches errors or empty results, and asks the model to fix the query. | Harsh |
| **Ambiguity check** | Flags questions that are underspecified or map to more than one possible query. Evaluated on AmbiQT. | Kanad |

Optional: a **larger model reference** (owner: Kanad), a bigger off-the-shelf model run through the same interface, so we can show how far the three trained approaches are from it.

Each component should talk to models only through the `TextToSQLModel` interface in `common/`, so it works with all three approaches. When we report results, each component should be something we can switch on or off for ablations.
