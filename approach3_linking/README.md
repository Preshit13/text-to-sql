# approach3_linking/

Approach 3: a **BERT-style schema linking classifier** combined with a **separate small SQL generator**.

Planned contents:

- Schema linking classifier that scores how relevant each table and column is to the question
- Pruning the schema down to the linked tables and columns
- Small SQL generator that takes the question plus the pruned schema
- A `TextToSQLModel` subclass (see `common/interface.py`) that runs both stages

Owner: Kanad
