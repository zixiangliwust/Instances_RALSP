# Instances_Reconfigurable_ALSP

## 1. Instances for reconfigurable assembly line scheduling problems

This repository (`Instances_Reconfigurable_ALSP`) contains the benchmark instances used in [1], stored in the `Instances` folder. The reconfigurable assembly line scheduling problem (RALSP) determines product sequencing and batch switching decisions while simultaneously considering:

- reconfiguration cost;
- production workload equalization;
- logistics leveling.

Paper [1] presents a linearized multi-objective model and a Q-learning-based multi-objective hyper-heuristic algorithm. Reference [2] is the earlier related study on the same scheduling problem using an improved multi-objective particle swarm optimization algorithm.

### Instance files

The `Instances` folder contains 122 text files:

- `instance_001.txt` through `instance_120.txt`: 120 generated benchmark instances;
- `example_of_english_paper.txt`: illustrative example with English field labels;
- `example_of_paper.txt`: additional illustrative example.

For the 120 generated benchmark instances:

- each instance includes 4 product types;
- the workstation counts are 5, 10, 15, 20, 25, and 30, with 20 instances for each scale;
- total product demand ranges from 10 to 29, and each demand total occurs once at each workstation scale;
- the number of part types ranges from 12 to 16;
- the generated interval time is 5 time units;
- processing times range from 6 to 25 time units;
- diagonal product-switching costs are zero, and the generated switching-cost values are at most 12.

The two illustrative example files may use smaller parameter values than the generated benchmark set.

### Instance format

Each instance uses tagged plain-text fields in the following order:

```text
<number of products>
4

<product cycle>
product_id demand
...

<number of workstations>
workstation_count

<station length>
length_1 length_2 ... length_n

<working hours>
product_id time_1 time_2 ... time_n
...

<interval time>
interval_time

<product switching cost>
from_product,to_product switching_cost
...

<number of parts>
part_count

<optional frequency>
A_l B_l
...

<product assembly parts>
requirement_1 requirement_2 ... requirement_part_count
...
```

In the `<product cycle>` section, the first value is the product identifier and the second value is its demand/cycle quantity used by the parser.

## 2. Code and result archives

The repository also includes two DOI-tagged archives:

- `Code  in 10.1371journal.pone.0348884.zip`: source code archive for paper [1], preserving the former `Code/` file tree;
- `Results in 10.1371journal.pone.0348884.zip`: experimental result archive for paper [1], preserving the former `results/` files.

## References

[1] Haoyi Zhao, Xiangming Huang, Guoliang Liu, Zixiang Li, Fan Chen, Gaojie Lu. Learning-based multi-objective hyper-heuristic algorithm for reconfigurable assembly line scheduling problems. *PLOS ONE*, 2026, 21(5): e0348884. DOI: [10.1371/journal.pone.0348884](https://doi.org/10.1371/journal.pone.0348884).

[2] 董可欣, 李梓响, 郑晨昱, 张子凯, 张利平, 唐秋华. 基于改进多目标粒子群算法的可重构装配线调度. 组合机床与自动化加工技术, 2025, (1): 234–240.

The 120-instance set in this repository corresponds to the computational study in [1]. Reference [2] is an earlier related study and reports a separate set of 100 test cases; its experiment description should not be interpreted as a one-to-one mapping to all 120 files in this repository.

The other instances for assembly/disassembly line balancing and related scheduling problems in papers by our team are accessible on GitHub at [https://github.com/zixiangliwust?tab=repositories](https://github.com/zixiangliwust?tab=repositories).

---

## Document Index

- [Descriptions of instance set (DOCX)](Descriptions%20of%20instance%20set.docx) — original instance-set description
- [Code archive](Code%20%20in%2010.1371journal.pone.0348884.zip) — source code for paper [1]
- [Results archive](Results%20in%2010.1371journal.pone.0348884.zip) — experimental results for paper [1]
- [CHANGELOG.md](CHANGELOG.md) — version history and changelog
- [VERSION](VERSION) — current version
- [LICENSE](LICENSE) — license

**Maintainer:** IISO Team ｜ **Version:** 3.1.0 ｜ **Last Updated:** 2026-12-26
