# Data

`german.data` is the Statlog (German Credit Data) set from the UCI Machine
Learning Repository, contributed by Hans Hofmann (1994):
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

It is licensed CC BY 4.0. The file here is the original space-separated
version with symbolic codes (A11, A12, ...), 1000 rows, 20 attributes and
the target in the last column (1 = good, 2 = bad).

    sha256  b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871

Notes on the attributes that matter for this project:

- `personal_status` mixes sex and marital status, and code A92 lumps
  together divorced, separated and married women. No single women (A95)
  appear in the data at all.
- 963 of the 1000 applicants are coded as foreign workers (A201).
- 907 have no co-applicant or guarantor (`other_debtors` = A101).
- The dataset's documentation includes a cost matrix: accepting a bad
  applicant costs 5, rejecting a good one costs 1. That is where the
  decline threshold P(bad) > 1/6 used throughout comes from.
- Grömping (2019) showed that the code table distributed with the data has
  some errors (for example in `credit_history` and `personal_status`).
  I kept the original labels because they are what every published result
  on this dataset uses, but treat the meaning of those two attributes with
  some suspicion.
