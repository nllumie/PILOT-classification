# Datasets used in CSCI447P013

The cached arrays of the 31 classification datasets are in this repository (`Data/main_cache`, `Data/openml_cache`, `Data/pmlb_classification`, about 8 MB), so the notebook runs without downloading anything. The links below are the original sources.

## Classification main study (31 datasets)

| Dataset | Source | Rows | Link |
|---|---|---|---|
| irish | PMLB | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/irish |
| openml_dresses_sales | OpenML 23381 | 500 | https://www.openml.org/d/23381 |
| openml_cylinder_bands | OpenML 6332 | 540 | https://www.openml.org/d/6332 |
| main_breast_cancer_wdbc | scikit-learn | 569 | https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html |
| openml_ilpd | OpenML 1480 | 583 | https://www.openml.org/d/1480 |
| profb | PMLB | 672 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/profb |
| openml_credit_approval | OpenML 29 | 690 | https://www.openml.org/d/29 |
| openml_breast_w | OpenML 15 | 699 | https://www.openml.org/d/15 |
| openml_blood_transfusion_service_center | OpenML 1464 | 748 | https://www.openml.org/d/1464 |
| main_pima | OpenML 37 | 768 | https://www.openml.org/d/37 |
| tic_tac_toe | PMLB | 958 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/tic_tac_toe |
| tokyo1 | PMLB | 959 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/tokyo1 |
| openml_credit_g | OpenML 31 | 1000 | https://www.openml.org/d/31 |
| openml_qsar_biodeg | OpenML 1494 | 1055 | https://www.openml.org/d/1494 |
| main_banknote | UCI 267 | 1372 | https://archive.ics.uci.edu/dataset/267 |
| openml_pc4 | OpenML 1049 | 1458 | https://www.openml.org/d/1049 |
| openml_pc3 | OpenML 1050 | 1563 | https://www.openml.org/d/1050 |
| openml_kc1 | OpenML 1067 | 2109 | https://www.openml.org/d/1067 |
| openml_ozone_level_8hr | OpenML 1487 | 2534 | https://www.openml.org/d/1487 |
| hypothyroid | PMLB | 3163 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/hypothyroid |
| chess | PMLB | 3196 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/chess |
| openml_Internet_Advertisements | OpenML 40978 | 3279 | https://www.openml.org/d/40978 |
| openml_Bioresponse | OpenML 4134 | 3751 | https://www.openml.org/d/4134 |
| openml_sick | OpenML 38 | 3772 | https://www.openml.org/d/38 |
| spambase | PMLB | 4601 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/spambase |
| openml_wilt | OpenML 40983 | 4839 | https://www.openml.org/d/40983 |
| churn | PMLB | 5000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/churn |
| phoneme | PMLB | 5404 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/phoneme |
| clean2 | PMLB | 6598 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/clean2 |
| mushroom | PMLB | 8124 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/mushroom |
| coil2000 | PMLB | 9822 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/coil2000 |

## Regression rerun (119 datasets, 118 used)

Downloaded with `python download_data.py` (original RaFFLE code; about 720 MB, not stored in the repository). Results are in `Output/reduced_run/results_10k.csv`.

| ID | Name | Rows | Link |
|---|---|---|---|
| pmlb_1027 | ESL | 488 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1027_ESL |
| pmlb_1028 | SWD | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1028_SWD |
| pmlb_1029 | LEV | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1029_LEV |
| pmlb_1030 | ERA | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1030_ERA |
| pmlb_1089 | USCrime | 47 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1089_USCrime |
| pmlb_1096 | FacultySalaries | 50 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/1096_FacultySalaries |
| pmlb_192 | vineyard | 52 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/192_vineyard |
| pmlb_197 | cpu_act | 8192 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/197_cpu_act |
| pmlb_210 | cloud | 108 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/210_cloud |
| pmlb_225 | puma8NH | 8192 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/225_puma8NH |
| pmlb_227 | cpu_small | 8192 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/227_cpu_small |
| pmlb_228 | elusage | 55 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/228_elusage |
| pmlb_229 | pwLinear | 200 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/229_pwLinear |
| pmlb_230 | machine_cpu | 209 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/230_machine_cpu |
| pmlb_294 | satellite_image | 6435 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/294_satellite_image |
| pmlb_4544 | GeographicalOriginalofMusic | 1059 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/4544_GeographicalOriginalofMusic |
| pmlb_485 | analcatdata_vehicle | 48 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/485_analcatdata_vehicle |
| pmlb_503 | wind | 6574 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/503_wind |
| pmlb_505 | tecator | 240 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/505_tecator |
| pmlb_519 | vinnie | 380 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/519_vinnie |
| pmlb_522 | pm10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/522_pm10 |
| pmlb_523 | analcatdata_neavote | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/523_analcatdata_neavote |
| pmlb_527 | analcatdata_election2000 | 67 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/527_analcatdata_election2000 |
| pmlb_529 | pollen | 3848 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/529_pollen |
| pmlb_542 | pollution | 60 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/542_pollution |
| pmlb_547 | no2 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/547_no2 |
| pmlb_556 | analcatdata_apnea2 | 475 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/556_analcatdata_apnea2 |
| pmlb_557 | analcatdata_apnea1 | 475 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/557_analcatdata_apnea1 |
| pmlb_560 | bodyfat | 252 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/560_bodyfat |
| pmlb_561 | cpu | 209 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/561_cpu |
| pmlb_562 | cpu_small | 8192 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/562_cpu_small |
| pmlb_573 | cpu_act | 8192 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/573_cpu_act |
| pmlb_579 | fri_c0_250_5 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/579_fri_c0_250_5 |
| pmlb_581 | fri_c3_500_25 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/581_fri_c3_500_25 |
| pmlb_582 | fri_c1_500_25 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/582_fri_c1_500_25 |
| pmlb_583 | fri_c1_1000_50 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/583_fri_c1_1000_50 |
| pmlb_584 | fri_c4_500_25 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/584_fri_c4_500_25 |
| pmlb_586 | fri_c3_1000_25 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/586_fri_c3_1000_25 |
| pmlb_588 | fri_c4_1000_100 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/588_fri_c4_1000_100 |
| pmlb_589 | fri_c2_1000_25 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/589_fri_c2_1000_25 |
| pmlb_590 | fri_c0_1000_50 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/590_fri_c0_1000_50 |
| pmlb_591 | fri_c1_100_10 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/591_fri_c1_100_10 |
| pmlb_592 | fri_c4_1000_25 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/592_fri_c4_1000_25 |
| pmlb_593 | fri_c1_1000_10 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/593_fri_c1_1000_10 |
| pmlb_594 | fri_c2_100_5 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/594_fri_c2_100_5 |
| pmlb_595 | fri_c0_1000_10 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/595_fri_c0_1000_10 |
| pmlb_596 | fri_c2_250_5 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/596_fri_c2_250_5 |
| pmlb_597 | fri_c2_500_5 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/597_fri_c2_500_5 |
| pmlb_598 | fri_c0_1000_25 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/598_fri_c0_1000_25 |
| pmlb_599 | fri_c2_1000_5 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/599_fri_c2_1000_5 |
| pmlb_601 | fri_c1_250_5 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/601_fri_c1_250_5 |
| pmlb_602 | fri_c3_250_10 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/602_fri_c3_250_10 |
| pmlb_603 | fri_c0_250_50 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/603_fri_c0_250_50 |
| pmlb_604 | fri_c4_500_10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/604_fri_c4_500_10 |
| pmlb_605 | fri_c2_250_25 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/605_fri_c2_250_25 |
| pmlb_606 | fri_c2_1000_10 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/606_fri_c2_1000_10 |
| pmlb_607 | fri_c4_1000_50 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/607_fri_c4_1000_50 |
| pmlb_608 | fri_c3_1000_10 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/608_fri_c3_1000_10 |
| pmlb_609 | fri_c0_1000_5 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/609_fri_c0_1000_5 |
| pmlb_611 | fri_c3_100_5 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/611_fri_c3_100_5 |
| pmlb_612 | fri_c1_1000_5 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/612_fri_c1_1000_5 |
| pmlb_613 | fri_c3_250_5 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/613_fri_c3_250_5 |
| pmlb_615 | fri_c4_250_10 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/615_fri_c4_250_10 |
| pmlb_616 | fri_c4_500_50 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/616_fri_c4_500_50 |
| pmlb_617 | fri_c3_500_5 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/617_fri_c3_500_5 |
| pmlb_618 | fri_c3_1000_50 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/618_fri_c3_1000_50 |
| pmlb_620 | fri_c1_1000_25 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/620_fri_c1_1000_25 |
| pmlb_621 | fri_c0_100_10 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/621_fri_c0_100_10 |
| pmlb_622 | fri_c2_1000_50 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/622_fri_c2_1000_50 |
| pmlb_623 | fri_c4_1000_10 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/623_fri_c4_1000_10 |
| pmlb_624 | fri_c0_100_5 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/624_fri_c0_100_5 |
| pmlb_626 | fri_c2_500_50 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/626_fri_c2_500_50 |
| pmlb_627 | fri_c2_500_10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/627_fri_c2_500_10 |
| pmlb_628 | fri_c3_1000_5 | 1000 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/628_fri_c3_1000_5 |
| pmlb_631 | fri_c1_500_5 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/631_fri_c1_500_5 |
| pmlb_633 | fri_c0_500_25 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/633_fri_c0_500_25 |
| pmlb_634 | fri_c2_100_10 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/634_fri_c2_100_10 |
| pmlb_635 | fri_c0_250_10 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/635_fri_c0_250_10 |
| pmlb_637 | fri_c1_500_50 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/637_fri_c1_500_50 |
| pmlb_641 | fri_c1_500_10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/641_fri_c1_500_10 |
| pmlb_643 | fri_c2_500_25 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/643_fri_c2_500_25 |
| pmlb_644 | fri_c4_250_25 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/644_fri_c4_250_25 |
| pmlb_645 | fri_c3_500_50 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/645_fri_c3_500_50 |
| pmlb_646 | fri_c3_500_10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/646_fri_c3_500_10 |
| pmlb_647 | fri_c1_250_10 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/647_fri_c1_250_10 |
| pmlb_648 | fri_c1_250_50 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/648_fri_c1_250_50 |
| pmlb_649 | fri_c0_500_5 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/649_fri_c0_500_5 |
| pmlb_650 | fri_c0_500_50 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/650_fri_c0_500_50 |
| pmlb_651 | fri_c0_100_25 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/651_fri_c0_100_25 |
| pmlb_653 | fri_c0_250_25 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/653_fri_c0_250_25 |
| pmlb_654 | fri_c0_500_10 | 500 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/654_fri_c0_500_10 |
| pmlb_656 | fri_c1_100_5 | 100 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/656_fri_c1_100_5 |
| pmlb_657 | fri_c2_250_10 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/657_fri_c2_250_10 |
| pmlb_658 | fri_c3_250_25 | 250 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/658_fri_c3_250_25 |
| pmlb_659 | sleuth_ex1714 | 47 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/659_sleuth_ex1714 |
| pmlb_663 | rabe_266 | 120 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/663_rabe_266 |
| pmlb_665 | sleuth_case2002 | 147 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/665_sleuth_case2002 |
| pmlb_666 | rmftsa_ladata | 508 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/666_rmftsa_ladata |
| pmlb_678 | visualizing_environmental | 111 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/678_visualizing_environmental |
| pmlb_687 | sleuth_ex1605 | 62 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/687_sleuth_ex1605 |
| pmlb_690 | visualizing_galaxy | 323 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/690_visualizing_galaxy |
| pmlb_695 | chatfield_4 | 235 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/695_chatfield_4 |
| pmlb_706 | sleuth_case1202 | 93 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/706_sleuth_case1202 |
| pmlb_712 | chscase_geyser1 | 222 | https://github.com/EpistasisLab/pmlb/tree/master/datasets/712_chscase_geyser1 |
| uci_1 | Abalone | 4177 | https://archive.ics.uci.edu/dataset/1 |
| uci_10 | Automobile | 159 | https://archive.ics.uci.edu/dataset/10 |
| uci_162 | Forest Fires | 517 | https://archive.ics.uci.edu/dataset/162 |
| uci_165 | Concrete Compressive Strength | 1030 | https://archive.ics.uci.edu/dataset/165 |
| uci_183 | Communities and Crime | 1993 | https://archive.ics.uci.edu/dataset/183 |
| uci_186 | Wine Quality | 6497 | https://archive.ics.uci.edu/dataset/186 |
| uci_291 | Airfoil Self-Noise | 1503 | https://archive.ics.uci.edu/dataset/291 |
| uci_294 | Combined Cycle Power Plant | 9568 | https://archive.ics.uci.edu/dataset/294 |
| uci_368 | Facebook Metrics | 495 | https://archive.ics.uci.edu/dataset/368 |
| uci_409 | Daily Demand Forecasting Orders | 60 | https://archive.ics.uci.edu/dataset/409 |
| uci_477 | Real Estate Valuation | 414 | https://archive.ics.uci.edu/dataset/477 |
| uci_597 | Productivity Prediction of Garment Employees | 691 | https://archive.ics.uci.edu/dataset/597 |
| uci_60 | Liver Disorders | 345 | https://archive.ics.uci.edu/dataset/60 |
| uci_87 | Servo | 167 | https://archive.ics.uci.edu/dataset/87 |
| uci_9 | Auto MPG | 392 | https://archive.ics.uci.edu/dataset/9 |
