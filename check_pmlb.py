from pmlb import regression_dataset_names as r, classification_dataset_names as c
ids = [1027,1028,1029,1030,1089,1096,1191,1193,1196,1199,1201,1203,1595,192,195]
for i in ids:
    m = [n for n in r + c if n.split("_")[0] == str(i)]
    print(i, "regression" if any(n.split("_")[0]==str(i) for n in r) else "-", m)
