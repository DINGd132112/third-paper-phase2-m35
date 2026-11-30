# M3.5 analysis tables (auto-generated)

## Ranking (macro over families)

### cross_pearson

| method | value |
|---|---:|
| D1 | 0.8117 |
| D0 | 0.8109 |
| A0 | 0.8109 |
| A2 | 0.8073 |
| E | 0.8023 |
| G_beta_10 | 0.7621 |
| G | 0.7471 |
| H_frozen | 0.7100 |
| B2 | 0.7023 |
| F | 0.6967 |
| B3 | 0.6813 |
| G_beta_0.1 | 0.6805 |
| H | 0.6709 |
| B | 0.6562 |
| C | 0.6542 |
| A_wide | 0.6516 |
| A | 0.6499 |
| H_random | 0.6496 |
| H_init_only | 0.0527 |

### cross_nrmse

| method | value |
|---|---:|
| D1 | 0.5538 |
| D0 | 0.5541 |
| A0 | 0.5541 |
| A2 | 0.5795 |
| E | 0.5906 |
| B3 | 0.6379 |
| G_beta_10 | 0.6442 |
| G | 0.6457 |
| B2 | 0.6688 |
| F | 0.6717 |
| H_frozen | 0.6753 |
| G_beta_0.1 | 0.6788 |
| B | 0.7033 |
| H | 0.7059 |
| C | 0.7067 |
| A_wide | 0.7179 |
| A | 0.7200 |
| H_random | 0.7224 |
| H_init_only | 1.0021 |

### crps

| method | value |
|---|---:|
| D1 | 0.4759 |
| D0 | 0.4759 |
| A0 | 0.4759 |
| A2 | 0.5005 |
| E | 0.5054 |
| B3 | 0.5169 |
| F | 0.5279 |
| B2 | 0.5318 |
| H_frozen | 0.5318 |
| G_beta_10 | 0.5321 |
| H | 0.5345 |
| G | 0.5389 |
| H_random | 0.5408 |
| G_beta_0.1 | 0.5489 |
| B | 0.5559 |
| C | 0.5584 |
| A_wide | 0.5593 |
| A | 0.5598 |
| H_init_only | 5.5709 |

### score_rmse

| method | value |
|---|---:|
| D0 | 0.1137 |
| A0 | 0.1137 |
| D1 | 0.1138 |
| A2 | 0.1168 |
| E | 0.1193 |
| G_beta_10 | 0.1260 |
| G | 0.1294 |
| G_beta_0.1 | 0.1609 |
| B3 | 0.1756 |
| H_frozen | 0.1764 |
| B2 | 0.1816 |
| F | 0.1839 |
| H | 0.1900 |
| H_random | 0.1967 |
| B | 0.1993 |
| C | 0.2005 |
| A | 0.2075 |
| A_wide | 0.2101 |
| H_init_only | 1.1788 |

### score_gap_rmse

| method | value |
|---|---:|
| G_beta_0.1 | 0.1475 |
| G | 0.0993 |
| G_beta_10 | 0.0828 |

## Family-level cross-Pearson / cross-NRMSE / CRPS (mean±sd)
| method | gaussian crossP | gaussian NRMSE | gaussian CRPS | mixture crossP | mixture NRMSE | mixture CRPS | student_t crossP | student_t NRMSE | student_t CRPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D0 | 0.9693±0.0078 | 0.2114±0.0221 | 0.4567±0.0146 | 0.5239±0.0432 | 1.0909±0.0738 | 0.5183±0.0133 | 0.9397±0.0070 | 0.3601±0.0277 | 0.4527±0.0173 |
| A | 0.9662±0.0121 | 0.3102±0.0205 | 0.5292±0.0251 | 0.1266±0.0367 | 1.2579±0.0733 | 0.6001±0.0226 | 0.8569±0.0155 | 0.5919±0.0289 | 0.5502±0.0436 |
| B | 0.9677±0.0116 | 0.2981±0.0178 | 0.5284±0.0250 | 0.1315±0.0369 | 1.2495±0.0728 | 0.6004±0.0223 | 0.8693±0.0132 | 0.5623±0.0239 | 0.5389±0.0387 |
| C | 0.9675±0.0119 | 0.2972±0.0184 | 0.5270±0.0248 | 0.1315±0.0372 | 1.2515±0.0733 | 0.6005±0.0226 | 0.8636±0.0149 | 0.5715±0.0318 | 0.5476±0.0447 |
| D1 | 0.9689±0.0080 | 0.2125±0.0226 | 0.4567±0.0146 | 0.5258±0.0430 | 1.0921±0.0732 | 0.5180±0.0135 | 0.9404±0.0070 | 0.3569±0.0282 | 0.4530±0.0174 |
| E | 0.9586±0.0116 | 0.2483±0.0411 | 0.4774±0.0220 | 0.5243±0.0327 | 1.1039±0.0752 | 0.5502±0.0273 | 0.9240±0.0149 | 0.4195±0.0908 | 0.4886±0.0420 |
| F | 0.9644±0.0084 | 0.2961±0.0224 | 0.5059±0.0236 | 0.2237±0.0557 | 1.2041±0.0610 | 0.5638±0.0173 | 0.9021±0.0130 | 0.5148±0.0373 | 0.5141±0.0414 |
| G | 0.9729±0.0041 | 0.2480±0.0133 | 0.5087±0.0198 | 0.3765±0.0465 | 1.2069±0.0392 | 0.5924±0.0232 | 0.8921±0.0094 | 0.4823±0.0210 | 0.5154±0.0257 |
| H | 0.9681±0.0078 | 0.2987±0.0482 | 0.5149±0.0453 | 0.1503±0.0904 | 1.2929±0.0740 | 0.5726±0.0242 | 0.8942±0.0173 | 0.5262±0.0437 | 0.5158±0.0467 |
| A0 | 0.9693±0.0078 | 0.2114±0.0221 | 0.4567±0.0146 | 0.5239±0.0432 | 1.0909±0.0738 | 0.5183±0.0133 | 0.9397±0.0070 | 0.3601±0.0277 | 0.4527±0.0173 |
| A2 | 0.9617±0.0167 | 0.2321±0.0544 | 0.4732±0.0293 | 0.5284±0.0400 | 1.1151±0.1418 | 0.5539±0.0439 | 0.9319±0.0086 | 0.3912±0.0312 | 0.4745±0.0260 |
| A_wide | 0.9686±0.0097 | 0.3167±0.0374 | 0.5320±0.0316 | 0.1202±0.0341 | 1.2618±0.0615 | 0.6014±0.0202 | 0.8659±0.0168 | 0.5752±0.0335 | 0.5444±0.0425 |
| B2 | 0.9681±0.0070 | 0.2948±0.0256 | 0.5065±0.0259 | 0.2260±0.0593 | 1.2166±0.0730 | 0.5643±0.0202 | 0.9127±0.0116 | 0.4949±0.0371 | 0.5247±0.0463 |
| B3 | 0.9713±0.0055 | 0.2672±0.0229 | 0.4926±0.0227 | 0.1579±0.0669 | 1.1768±0.0414 | 0.5464±0.0207 | 0.9148±0.0076 | 0.4696±0.0239 | 0.5116±0.0474 |
| G_beta_0.1 | 0.9699±0.0090 | 0.2777±0.0313 | 0.5240±0.0238 | 0.1852±0.0410 | 1.2475±0.0585 | 0.5919±0.0175 | 0.8863±0.0119 | 0.5111±0.0179 | 0.5309±0.0374 |
| G_beta_10 | 0.9713±0.0072 | 0.2492±0.0210 | 0.4912±0.0131 | 0.4286±0.0447 | 1.1915±0.0479 | 0.5851±0.0299 | 0.8863±0.0135 | 0.4918±0.0235 | 0.5199±0.0156 |
| H_random | 0.9633±0.0104 | 0.3141±0.0329 | 0.5127±0.0387 | 0.0972±0.0632 | 1.3240±0.1058 | 0.5738±0.0218 | 0.8884±0.0234 | 0.5290±0.0550 | 0.5358±0.0402 |
| H_init_only | 0.1653±0.3578 | 0.9925±0.0233 | 5.5684±0.0549 | -0.0061±0.0214 | 1.0098±0.0058 | 5.5709±0.0546 | -0.0010±0.0398 | 1.0040±0.0032 | 5.5735±0.0546 |
| H_frozen | 0.9652±0.0126 | 0.2889±0.0373 | 0.5132±0.0342 | 0.2796±0.0956 | 1.1972±0.0682 | 0.5579±0.0128 | 0.8852±0.0147 | 0.5397±0.0280 | 0.5243±0.0435 |

## Q1 anchor (E)

verdict: **improves_diffusion_only**

| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| E_vs_A_cross_pearson_macro | +0.1524 | [+0.1453, +0.1589] | 0.0020 | 0.0137 | 10 | +13.287 |
| E_vs_A_cross_nrmse_macro | -0.1294 | [-0.1525, -0.1032] | 0.0020 | 0.0137 | 10 | -3.046 |
| E_vs_A_crps_macro | -0.0544 | [-0.0719, -0.0336] | 0.0039 | 0.0137 | 10 | -1.661 |
| E_vs_A_score_rmse_macro | -0.0882 | [-0.0981, -0.0784] | 0.0020 | 0.0137 | 10 | -5.253 |
| E_vs_C_cross_pearson_macro | +0.1481 | [+0.1412, +0.1548] | 0.0020 | 0.0137 | 10 | +12.771 |
| E_vs_A_cross_pearson_mixture | +0.3977 | [+0.3734, +0.4228] | 0.0020 | 0.0137 | 10 | +9.498 |
| E_vs_A_cross_nrmse_mixture | -0.1540 | [-0.2119, -0.0902] | 0.0059 | 0.0137 | 10 | -1.486 |

```json
{
  "beat_A": true,
  "beat_C": true,
  "mixture_nrmse_improvement": 0.12242507723666352,
  "mixture_ok": false,
  "crps_ci_ok": true,
  "cost_ratio_vs_A": 2.186068905219878,
  "cost_ok": true
}
```

## Q2 features (F)

verdict: **improves_diffusion_only**

| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| F_vs_A_cross_pearson_macro | +0.0468 | [+0.0379, +0.0559] | 0.0020 | 0.0156 | 10 | +3.073 |
| F_vs_A_score_rmse_macro | -0.0235 | [-0.0319, -0.0153] | 0.0020 | 0.0156 | 10 | -1.667 |
| F_vs_A_crps_macro | -0.0319 | [-0.0400, -0.0237] | 0.0020 | 0.0156 | 10 | -2.286 |
| F_vs_A_cross_pearson_mixture | +0.0971 | [+0.0684, +0.1243] | 0.0020 | 0.0156 | 10 | +2.025 |
| F_vs_B3_cross_pearson_macro | +0.0154 | [-0.0025, +0.0303] | 0.1230 | 0.2461 | 10 | +0.545 |
| B3_vs_A_cross_pearson_macro | +0.0314 | [+0.0164, +0.0484] | 0.0039 | 0.0156 | 10 | +1.164 |
| A_wide_vs_A_cross_pearson_macro | +0.0017 | [-0.0110, +0.0142] | 0.7637 | 0.7637 | 10 | +0.078 |
| F_vs_A_wide_cross_pearson_macro | +0.0451 | [+0.0309, +0.0582] | 0.0039 | 0.0156 | 10 | +1.891 |

```json
{
  "beat_A": true,
  "mixture_improved": true,
  "features_required": false,
  "capacity_controlled": true
}
```

## Q3 distillation (G)

verdict: **efficiency_or_fit_gain_only**

| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| G_vs_A_cross_pearson_macro | +0.0972 | [+0.0864, +0.1086] | 0.0020 | 0.0117 | 10 | +5.144 |
| G_vs_A_score_rmse_macro | -0.0780 | [-0.0861, -0.0704] | 0.0020 | 0.0117 | 10 | -5.801 |
| G_vs_A_cross_nrmse_macro | -0.0743 | [-0.0878, -0.0620] | 0.0020 | 0.0117 | 10 | -3.372 |
| G_vs_A_crps_macro | -0.0210 | [-0.0300, -0.0112] | 0.0078 | 0.0117 | 10 | -1.293 |
| G_vs_D1_cross_pearson_macro | -0.0646 | [-0.0753, -0.0544] | 0.0020 | 0.0117 | 10 | -3.626 |
| G_vs_D1_cross_nrmse_macro | +0.0919 | [+0.0780, +0.1055] | 0.0020 | 0.0117 | 10 | +3.937 |

```json
{
  "improves_over_A": true,
  "beats_D1": false,
  "convergence": {
    "metric": "steps_to_90pct_val_dsm",
    "n": 10,
    "mean_diff": -113.3333333333333,
    "median_diff": -33.33333333333326,
    "ci_low": -246.66666666666666,
    "ci_high": 4.5474735088646414e-14,
    "p_value": 0.1640625,
    "faster": false
  },
  "student_teacher_gap_rmse": 0.0993120538526111,
  "student_teacher_gap_nrmse": 0.0800829772835359
}
```

## Q4 initialization (H)

verdict: **supported_initialization**

| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| H_vs_H_random_cross_pearson_macro | +0.0213 | [+0.0079, +0.0374] | 0.0098 | 0.0488 | 10 | +0.838 |
| H_vs_H_random_score_rmse_macro | -0.0067 | [-0.0126, -0.0010] | 0.0684 | 0.1992 | 10 | -0.683 |
| H_vs_H_random_cross_nrmse_macro | -0.0164 | [-0.0315, -0.0019] | 0.0664 | 0.1992 | 10 | -0.652 |
| H_vs_H_random_crps_macro | -0.0063 | [-0.0133, +0.0008] | 0.1250 | 0.1992 | 10 | -0.529 |
| H_vs_H_random_cross_pearson_mixture | +0.0532 | [+0.0171, +0.0955] | 0.0176 | 0.0703 | 10 | +0.773 |

```json
{
  "final_gain": true,
  "convergence": {
    "metric": "steps_to_90pct_val_dsm",
    "n": 10,
    "mean_diff": 33.33333333333337,
    "median_diff": 83.33333333333337,
    "ci_low": -173.33333333333331,
    "ci_high": 210.0,
    "p_value": 0.74609375,
    "faster": false
  },
  "init_only_val_dsm": 0.9929990189770859
}
```

## Q5 best hybrid vs D1

verdict: **MDN_remains_best**

| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| E_vs_D1_cross_pearson_macro | -0.0094 | [-0.0145, -0.0037] | 0.0156 | 0.0469 | 10 | -1.010 |
| E_vs_D1_cross_nrmse_macro | +0.0368 | [+0.0139, +0.0591] | 0.0195 | 0.0469 | 10 | +0.947 |
| E_vs_D1_cross_pearson_mixture | -0.0015 | [-0.0151, +0.0116] | 0.8379 | 0.8379 | 10 | -0.068 |
| F_vs_D1_cross_pearson_macro | -0.1150 | [-0.1310, -0.0991] | 0.0020 | 0.0234 | 10 | -4.245 |
| F_vs_D1_cross_nrmse_macro | +0.1178 | [+0.0979, +0.1375] | 0.0020 | 0.0234 | 10 | +3.469 |
| F_vs_D1_cross_pearson_mixture | -0.3021 | [-0.3469, -0.2605] | 0.0020 | 0.0234 | 10 | -4.056 |
| G_vs_D1_cross_pearson_macro | -0.0646 | [-0.0753, -0.0544] | 0.0020 | 0.0234 | 10 | -3.626 |
| G_vs_D1_cross_nrmse_macro | +0.0919 | [+0.0780, +0.1055] | 0.0020 | 0.0234 | 10 | +3.937 |
| G_vs_D1_cross_pearson_mixture | -0.1493 | [-0.1789, -0.1183] | 0.0020 | 0.0234 | 10 | -2.859 |
| H_vs_D1_cross_pearson_macro | -0.1408 | [-0.1579, -0.1231] | 0.0020 | 0.0234 | 10 | -4.687 |
| H_vs_D1_cross_nrmse_macro | +0.1521 | [+0.1260, +0.1757] | 0.0020 | 0.0234 | 10 | +3.569 |
| H_vs_D1_cross_pearson_mixture | -0.3755 | [-0.4321, -0.3190] | 0.0020 | 0.0234 | 10 | -3.883 |

```json
{
  "best_hybrid": "E",
  "hybrids_tested": [
    "E",
    "F",
    "G",
    "H"
  ],
  "winners_vs_D1": [],
  "diagnostic_best_hybrid_by_test_macro": "E"
}
```

## Q6 attribution
| comparison | mean diff | 95% CI | p | p_holm | n | dz |
|---|---:|---|---:|---:|---:|---:|
| E_vs_A0_cross_pearson_macro | -0.0086 | [-0.0141, -0.0028] | 0.0234 | 0.2109 | 10 | -0.901 |
| E_vs_A0_cross_pearson_mixture | +0.0004 | [-0.0128, +0.0133] | 0.9727 | 1.0000 | 10 | +0.017 |
| A2_vs_E_cross_pearson_macro | +0.0050 | [-0.0031, +0.0122] | 0.2539 | 1.0000 | 10 | +0.383 |
| A2_vs_E_cross_pearson_mixture | +0.0041 | [-0.0138, +0.0201] | 0.6660 | 1.0000 | 10 | +0.142 |
| F_vs_A_cross_pearson_macro | +0.0468 | [+0.0379, +0.0559] | 0.0020 | 0.0430 | 10 | +3.073 |
| F_vs_A_cross_pearson_mixture | +0.0971 | [+0.0684, +0.1243] | 0.0020 | 0.0430 | 10 | +2.025 |
| B2_vs_F_cross_pearson_macro | +0.0055 | [+0.0025, +0.0093] | 0.0078 | 0.0938 | 10 | +0.955 |
| B2_vs_F_cross_pearson_mixture | +0.0023 | [-0.0028, +0.0088] | 0.5996 | 1.0000 | 10 | +0.231 |
| B3_vs_F_cross_pearson_macro | -0.0154 | [-0.0303, +0.0024] | 0.1230 | 0.8613 | 10 | -0.545 |
| B3_vs_F_cross_pearson_mixture | -0.0658 | [-0.1100, -0.0143] | 0.0391 | 0.3125 | 10 | -0.788 |
| G_vs_A_cross_pearson_macro | +0.0972 | [+0.0864, +0.1086] | 0.0020 | 0.0430 | 10 | +5.144 |
| G_vs_A_cross_pearson_mixture | +0.2499 | [+0.2229, +0.2784] | 0.0020 | 0.0430 | 10 | +5.328 |
| G_beta_10_vs_G_cross_pearson_macro | +0.0149 | [+0.0094, +0.0201] | 0.0039 | 0.0547 | 10 | +1.617 |
| G_beta_10_vs_G_cross_pearson_mixture | +0.0521 | [+0.0384, +0.0674] | 0.0020 | 0.0430 | 10 | +2.108 |
| G_beta_0.1_vs_G_cross_pearson_macro | -0.0667 | [-0.0798, -0.0562] | 0.0020 | 0.0430 | 10 | -3.331 |
| G_beta_0.1_vs_G_cross_pearson_mixture | -0.1912 | [-0.2264, -0.1608] | 0.0020 | 0.0430 | 10 | -3.376 |
| H_vs_H_random_cross_pearson_macro | +0.0213 | [+0.0079, +0.0374] | 0.0098 | 0.1074 | 10 | +0.838 |
| H_vs_H_random_cross_pearson_mixture | +0.0532 | [+0.0171, +0.0955] | 0.0176 | 0.1758 | 10 | +0.773 |
| H_frozen_vs_H_cross_pearson_macro | +0.0391 | [+0.0233, +0.0553] | 0.0039 | 0.0547 | 10 | +1.458 |
| H_frozen_vs_H_cross_pearson_mixture | +0.1293 | [+0.0763, +0.1853] | 0.0020 | 0.0430 | 10 | +1.396 |
| A_wide_vs_A_cross_pearson_macro | +0.0017 | [-0.0110, +0.0142] | 0.7637 | 1.0000 | 10 | +0.078 |
| A_wide_vs_A_cross_pearson_mixture | -0.0064 | [-0.0367, +0.0260] | 0.7246 | 1.0000 | 10 | -0.118 |

```json
{
  "efficiency": {
    "D0": {
      "params_total": 19468.0,
      "params_trainable": 19468.0,
      "flops_per_sample_estimate": 38400.0,
      "train_time_sec": 4.531066666666667,
      "teacher_train_time_sec": 0.0,
      "total_train_time_sec": 4.531066666666667,
      "infer_ms_per_sample": 0.0009743919270831294,
      "checkpoint_mb": 0.0742645263671875,
      "params_ratio_vs_A": 0.9305482529515797,
      "flops_ratio_vs_A": 0.9316770186335404
    },
    "A": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 5.642533333333333,
      "teacher_train_time_sec": 0.0,
      "total_train_time_sec": 5.642533333333333,
      "infer_ms_per_sample": 0.0005328792317719292,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "B": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 39.06793333333333,
      "teacher_train_time_sec": 0.0,
      "total_train_time_sec": 39.06793333333333,
      "infer_ms_per_sample": 0.0005436455078104696,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "C": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 14.053266666666667,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 18.584333333333333,
      "infer_ms_per_sample": 0.00052964290364677,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "D1": {
      "params_total": 19468.0,
      "params_trainable": 19468.0,
      "flops_per_sample_estimate": 38400.0,
      "train_time_sec": 16.6481,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 21.179166666666667,
      "infer_ms_per_sample": 0.0009990940755216782,
      "checkpoint_mb": 0.0742645263671875,
      "params_ratio_vs_A": 0.9305482529515797,
      "flops_ratio_vs_A": 0.9316770186335404
    },
    "E": {
      "params_total": 40389.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 79616.0,
      "train_time_sec": 7.803900000000001,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.334966666666666,
      "infer_ms_per_sample": 0.0015495862630227064,
      "checkpoint_mb": 0.15407180786132812,
      "params_ratio_vs_A": 1.9305482529515798,
      "flops_ratio_vs_A": 1.9316770186335404
    },
    "F": {
      "params_total": 43205.0,
      "params_trainable": 23737.0,
      "flops_per_sample_estimate": 85248.0,
      "train_time_sec": 7.898533333333333,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.4296,
      "infer_ms_per_sample": 0.0016914082031277884,
      "checkpoint_mb": 0.16481399536132812,
      "params_ratio_vs_A": 2.0651498494335834,
      "flops_ratio_vs_A": 2.0683229813664594
    },
    "G": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 8.141499999999999,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.672566666666668,
      "infer_ms_per_sample": 0.0005560481770809644,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "H": {
      "params_total": 54585.0,
      "params_trainable": 54585.0,
      "flops_per_sample_estimate": 108032.0,
      "train_time_sec": 6.7139,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 11.244966666666668,
      "infer_ms_per_sample": 0.0007636962890614681,
      "checkpoint_mb": 0.20822525024414062,
      "params_ratio_vs_A": 2.6091009033984993,
      "flops_ratio_vs_A": 2.62111801242236
    },
    "A0": {
      "params_total": 19468.0,
      "params_trainable": 19468.0,
      "flops_per_sample_estimate": 38400.0,
      "train_time_sec": 0.0,
      "teacher_train_time_sec": 0.0,
      "total_train_time_sec": 0.0,
      "infer_ms_per_sample": 0.000952915364583836,
      "checkpoint_mb": 0.0742645263671875,
      "params_ratio_vs_A": 0.9305482529515797,
      "flops_ratio_vs_A": 0.9316770186335404
    },
    "A2": {
      "params_total": 40389.0,
      "params_trainable": 40389.0,
      "flops_per_sample_estimate": 79616.0,
      "train_time_sec": 1.8073333333333332,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 6.3384,
      "infer_ms_per_sample": 0.0014993333333356874,
      "checkpoint_mb": 0.15407180786132812,
      "params_ratio_vs_A": 1.9305482529515798,
      "flops_ratio_vs_A": 1.9316770186335404
    },
    "A_wide": {
      "params_total": 23297.0,
      "params_trainable": 23297.0,
      "flops_per_sample_estimate": 45936.0,
      "train_time_sec": 5.518466666666666,
      "teacher_train_time_sec": 0.0,
      "total_train_time_sec": 5.518466666666666,
      "infer_ms_per_sample": 0.000499719401040258,
      "checkpoint_mb": 0.08887100219726562,
      "params_ratio_vs_A": 1.1135700970316906,
      "flops_ratio_vs_A": 1.1145186335403727
    },
    "B2": {
      "params_total": 43205.0,
      "params_trainable": 43205.0,
      "flops_per_sample_estimate": 85248.0,
      "train_time_sec": 12.209333333333333,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 16.740399999999998,
      "infer_ms_per_sample": 0.0016824687499992243,
      "checkpoint_mb": 0.16481399536132812,
      "params_ratio_vs_A": 2.0651498494335834,
      "flops_ratio_vs_A": 2.0683229813664594
    },
    "B3": {
      "params_total": 42565.0,
      "params_trainable": 23097.0,
      "flops_per_sample_estimate": 83968.0,
      "train_time_sec": 7.533966666666667,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.065033333333332,
      "infer_ms_per_sample": 0.0016960791015612393,
      "checkpoint_mb": 0.16237258911132812,
      "params_ratio_vs_A": 2.0345585775058552,
      "flops_ratio_vs_A": 2.0372670807453415
    },
    "G_beta_0.1": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 7.992966666666667,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.524033333333334,
      "infer_ms_per_sample": 0.0005545566406258325,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "G_beta_10": {
      "params_total": 20921.0,
      "params_trainable": 20921.0,
      "flops_per_sample_estimate": 41216.0,
      "train_time_sec": 8.010766666666667,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 12.541833333333335,
      "infer_ms_per_sample": 0.0005533375651044457,
      "checkpoint_mb": 0.07980728149414062,
      "params_ratio_vs_A": 1.0,
      "flops_ratio_vs_A": 1.0
    },
    "H_random": {
      "params_total": 54585.0,
      "params_trainable": 54585.0,
      "flops_per_sample_estimate": 108032.0,
      "train_time_sec": 6.5767,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 11.107766666666668,
      "infer_ms_per_sample": 0.0007120416666666721,
      "checkpoint_mb": 0.20822525024414062,
      "params_ratio_vs_A": 2.6091009033984993,
      "flops_ratio_vs_A": 2.62111801242236
    },
    "H_init_only": {
      "params_total": 54585.0,
      "params_trainable": 54585.0,
      "flops_per_sample_estimate": 108032.0,
      "train_time_sec": 0.008266666666666667,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 4.539333333333333,
      "infer_ms_per_sample": 0.0007975234374998456,
      "checkpoint_mb": 0.20822525024414062,
      "params_ratio_vs_A": 2.6091009033984993,
      "flops_ratio_vs_A": 2.62111801242236
    },
    "H_frozen": {
      "params_total": 54585.0,
      "params_trainable": 36665.0,
      "flops_per_sample_estimate": 108032.0,
      "train_time_sec": 5.951333333333333,
      "teacher_train_time_sec": 4.531066666666667,
      "total_train_time_sec": 10.4824,
      "infer_ms_per_sample": 0.0007772027994810046,
      "checkpoint_mb": 0.20822525024414062,
      "params_ratio_vs_A": 2.6091009033984993,
      "flops_ratio_vs_A": 2.62111801242236
    }
  },
  "anchors": {
    "E_anchor_nll": 1.1760802336533864,
    "A2_anchor_nll": 1.1739558021227519,
    "D0_nll": 1.1760802336533864,
    "D1_nll": 1.1759621326128642
  }
}
```

## Situations
- E: no fusion method exceeds the Jacobian-aware MDN
- C': distillation gives efficiency/fit gains only (not sensitivity innovation)
- D: MDN initialization improves final diffusion performance
- F: improves over standard diffusion but not proven to beat MDN
