import csv
import sys

with open("trajectories.tsv", encoding="utf-8") as spec, open(sys.argv[1]) as actual:
    target = csv.DictReader(spec, delimiter="\t")
    for row, got in zip(target, list(csv.reader(actual))[1:], strict=True):
        expected = [
            {"partial":"0", "full":"1"}[row["case"]], row["t"],
            {"北京":"1", "上海":"2"}[row["city"]], row["day"], row["request"],
            str(row["input"].startswith("返回") and row["output"] != "忽略").lower(),
        ]
        if got != expected:
            raise ValueError((row, got, expected))
