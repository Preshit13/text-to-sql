#!/bin/sh
# Downloads Spider, BIRD, AmbiQT and the official Spider evaluation script into data/
# (or into $TEXT2SQL_DATA_DIR) with the layout from data/README.md. Needs about 50 GB free.
# Run from the repo root:  sh common/download_data.sh
set -e
HERE=$(dirname $(realpath $0))
D=${TEXT2SQL_DATA_DIR:-$HERE/../data}
mkdir -p $D/raw $D/bird $D/third_party
cd $D/raw

# Spider (the zip from the Spider page, has train, dev, test and all databases)
gdown 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J -O spider_data.zip
unzip -q -o spider_data.zip -d $D/raw
rm -rf $D/spider && mv $D/raw/spider_data $D/spider

# BIRD dev
curl -L -o bird_dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
unzip -q -o bird_dev.zip -d $D/raw
rm -rf $D/bird/dev && mv $D/raw/dev_20240627 $D/bird/dev
(cd $D/bird/dev && unzip -q -o dev_databases.zip)

# BIRD train, about 9 GB zipped. One connection was very slow for me, so this downloads it in 32 pieces.
python $HERE/get_ranges.py https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip bird_train.zip 32
rm -rf bird_train.zip.parts
unzip -q -o bird_train.zip -d $D/bird
(cd $D/bird/train && unzip -q -o train_databases.zip)

# AmbiQT (ambiguity data) and the official Spider test-suite evaluation
[ -d $D/ambiqt ] || git clone --depth 1 https://github.com/testzer0/AmbiQT.git $D/ambiqt
[ -d $D/third_party/test-suite-sql-eval ] || git clone --depth 1 https://github.com/taoyds/test-suite-sql-eval $D/third_party/test-suite-sql-eval
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
echo "done. now run: python -m common.build_jsonl"
