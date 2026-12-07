"""Data quality audit + EDA for customer churn sample. Run: python analysis.py"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = "raw_customer_churn_sample.csv"
df = pd.read_csv(RAW)
log = []
def check(name, ok, detail=""):
    log.append((name, "PASS" if ok else "FAIL", detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

# ---------- 1. PROFILE ----------
print("Shape:", df.shape); print(df.dtypes); 
print("\nMissing:\n", df.isna().sum())
print("\nFull-row duplicates:", df.duplicated().sum(), "| duplicate IDs:", df.CustomerID.duplicated().sum())
print("\nNumeric summary:\n", df.describe().T)
for c in ["Gender","SubscriptionType","ContractType","PaymentMethod","Churn"]:
    print(f"\n{c}:\n", df[c].value_counts(dropna=False))

# Outliers via IQR (1.5x) and z-score
num = ["Age","TenureMonths","MonthlyCharges","TotalCharges","SupportTickets"]
rows = []
for c in num:
    q1,q3 = df[c].quantile([.25,.75]); iqr=q3-q1
    lo,hi = q1-1.5*iqr, q3+1.5*iqr
    out = df[(df[c]<lo)|(df[c]>hi)]
    rows.append(dict(column=c, lower_fence=round(lo,2), upper_fence=round(hi,2), n_outliers=len(out), ids=list(out.CustomerID)))
outliers = pd.DataFrame(rows); print("\nOutliers (IQR):\n", outliers)

# ---------- 2. CLEAN ----------
clean = df.copy()
for c in clean.select_dtypes(include=["object","string"]): clean[c] = clean[c].str.strip()
clean["Gender"] = clean.Gender.str.title()
clean["Churn"] = clean.Churn.str.title()
clean = clean.drop_duplicates()
# derived/validation fields
clean["ChurnFlag"] = (clean.Churn=="Yes").astype(int)
clean["ExpectedTotal"] = (clean.TenureMonths*clean.MonthlyCharges).round(2)
clean["TotalChargesDiff"] = (clean.TotalCharges-clean.ExpectedTotal).round(2)
clean["AgeGroup"] = pd.cut(clean.Age,[17,29,44,59,120],labels=["18-29","30-44","45-59","60+"])
clean["TenureBand"] = pd.cut(clean.TenureMonths,[0,6,12,24,100],labels=["0-6","7-12","13-24","25+"])

# ---------- 3. VALIDATION ----------
check("No missing values", clean[df.columns].isna().sum().sum()==0)
check("CustomerID unique", clean.CustomerID.is_unique)
check("CustomerID format CUST-####", clean.CustomerID.str.match(r"^CUST-\d{4}$").all())
check("Age within 18-100", clean.Age.between(18,100).all())
check("Tenure > 0", (clean.TenureMonths>0).all())
check("Charges > 0", (clean.MonthlyCharges>0).all() and (clean.TotalCharges>0).all())
check("SupportTickets >= 0", (clean.SupportTickets>=0).all())
check("TotalCharges == Tenure x Monthly (±0.01)", (clean.TotalChargesDiff.abs()<=0.01).all(),
      f"max diff={clean.TotalChargesDiff.abs().max()}")
check("Churn only Yes/No", clean.Churn.isin(["Yes","No"]).all())
check("One price per subscription tier", (clean.groupby("SubscriptionType").MonthlyCharges.nunique()==1).all())
check("Categories in expected sets",
      clean.ContractType.isin(["Month-to-Month","One Year","Two Year"]).all() and
      clean.SubscriptionType.isin(["Basic","Pro","Enterprise"]).all())
pd.DataFrame(log,columns=["check","result","detail"]).to_csv("validation_checks.csv",index=False)

out_cols = list(df.columns)+["ChurnFlag","AgeGroup","TenureBand"]
clean[out_cols].to_csv("clean_customer_churn.csv",index=False)
outliers.to_csv("outlier_report.csv",index=False)

# ---------- 4. EDA ----------
print("\nOverall churn rate:", round(clean.ChurnFlag.mean()*100,1),"%")
tables = {}
for c in ["ContractType","SubscriptionType","PaymentMethod","Gender","AgeGroup","TenureBand","SupportTickets"]:
    t = clean.groupby(c,observed=True).agg(customers=("ChurnFlag","size"),churned=("ChurnFlag","sum"),
          churn_rate_pct=("ChurnFlag",lambda s: round(s.mean()*100,1))).reset_index()
    tables[c]=t; print(f"\n{c}\n",t.to_string(index=False))
print("\nNumeric means by churn:\n", clean.groupby("Churn")[num].mean().round(2))
print("\nCorrelation with ChurnFlag:\n", clean[num+["ChurnFlag"]].corr()["ChurnFlag"].round(2))
clean.groupby("Churn")[num].mean().round(2).to_csv("numeric_by_churn.csv")
with open("segment_churn_rates.md","w") as f:
    for k,t in tables.items(): f.write(f"### {k}\n\n{t.to_markdown(index=False)}\n\n")

# ---------- 5. CHARTS ----------
plt.rcParams.update({"figure.dpi":110,"axes.spines.top":False,"axes.spines.right":False})
fig,ax = plt.subplots(1,4,figsize=(16,3.5))
for a,c in zip(ax,["Age","TenureMonths","MonthlyCharges","SupportTickets"]):
    a.hist(clean[c],bins=6,color="#4C78A8",edgecolor="white"); a.set_title(c)
plt.suptitle("Distributions of numeric columns"); plt.tight_layout(); plt.savefig("charts/01_distributions.png"); plt.close()

fig,ax = plt.subplots(1,4,figsize=(16,3.5))
for a,c in zip(ax,["Age","TenureMonths","MonthlyCharges","SupportTickets"]):
    clean.boxplot(column=c,by="Churn",ax=a,grid=False); a.set_title(c); a.set_xlabel("")
plt.suptitle("Numeric columns by churn status"); plt.tight_layout(); plt.savefig("charts/02_boxplots_by_churn.png"); plt.close()

fig,ax = plt.subplots(1,3,figsize=(14,3.8))
for a,c in zip(ax,["ContractType","SubscriptionType","PaymentMethod"]):
    t=tables[c]; a.bar(t[c],t.churn_rate_pct,color="#E45756"); a.set_ylim(0,110); a.set_title(f"Churn rate by {c}"); a.set_ylabel("%")
    for i,(v,n) in enumerate(zip(t.churn_rate_pct,t.customers)): a.text(i,v+2,f"{v:.0f}%\n(n={n})",ha="center",fontsize=8)
    a.tick_params(axis="x",labelsize=8)
plt.tight_layout(); plt.savefig("charts/03_churn_by_category.png"); plt.close()

fig,ax=plt.subplots(figsize=(5,3.8))
t=tables["SupportTickets"]; ax.bar(t.SupportTickets.astype(str),t.churn_rate_pct,color="#F58518")
ax.set_xlabel("Support tickets"); ax.set_ylabel("Churn rate %"); ax.set_title("Churn rate by support tickets")
plt.tight_layout(); plt.savefig("charts/04_churn_by_tickets.png"); plt.close()

fig,ax=plt.subplots(figsize=(5.5,4.5)); cm=clean[num+["ChurnFlag"]].corr()
im=ax.imshow(cm,cmap="coolwarm",vmin=-1,vmax=1); ax.set_xticks(range(len(cm))); ax.set_yticks(range(len(cm)))
ax.set_xticklabels(cm.columns,rotation=45,ha="right"); ax.set_yticklabels(cm.columns)
for i in range(len(cm)):
    for j in range(len(cm)): ax.text(j,i,f"{cm.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
plt.colorbar(im); ax.set_title("Correlation matrix"); plt.tight_layout(); plt.savefig("charts/05_correlation.png"); plt.close()

# ---------- 6. DATA DICTIONARY ----------
dd = [
("CustomerID","string","Unique customer identifier, format CUST-####","Original","Unique, no nulls"),
("Gender","category","Male / Female","Original","Title-cased, trimmed"),
("Age","int","Customer age in years","Original","18-100"),
("TenureMonths","int","Months as a customer","Original",">0"),
("SubscriptionType","category","Basic / Pro / Enterprise (one fixed price per tier)","Original",""),
("MonthlyCharges","float","Monthly fee in currency units","Original",">0"),
("TotalCharges","float","Lifetime billed amount","Original","= TenureMonths x MonthlyCharges (±0.01)"),
("ContractType","category","Month-to-Month / One Year / Two Year","Original",""),
("SupportTickets","int","Number of support tickets raised","Original",">=0"),
("PaymentMethod","category","Credit Card / Debit Card / UPI / Bank Transfer","Original",""),
("Churn","category","Yes = customer left, No = retained","Original","Yes/No"),
("ChurnFlag","int (0/1)","Numeric version of Churn (1 = churned)","Derived","Churn=='Yes'"),
("AgeGroup","category","18-29, 30-44, 45-59, 60+","Derived","From Age"),
("TenureBand","category","0-6, 7-12, 13-24, 25+ months","Derived","From TenureMonths"),
]
pd.DataFrame(dd,columns=["column","type","description","origin","validation_rule"]).to_csv("data_dictionary.csv",index=False)
print("\nDone.")
