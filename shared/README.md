# shared/

Pipeline components that any approach can add on top of its model:

- **Retrieval**: finds relevant tables and similar few-shot examples for a question.
- **Self-correction loop**: runs the generated SQL, catches errors or empty results, and asks the model to fix the query.
- **Ambiguity check**: flags questions that are underspecified or map to more than one possible query.

Each component should talk to models only through the `TextToSQLModel` interface in `common/`, so it works with all three approaches. When we report results, each component should be something we can switch on or off for ablations.
