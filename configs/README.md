# configs/

YAML config files for experiments. Each training or eval run should come from a single config file, so it can be reproduced.

See `example.yaml` for the convention. Name configs `<approach>_<dataset>_<short-description>.yaml`, e.g. `t5_spider_base.yaml`. The default seed is 42. Fields that only one approach uses go under that approach's own section in the file.
