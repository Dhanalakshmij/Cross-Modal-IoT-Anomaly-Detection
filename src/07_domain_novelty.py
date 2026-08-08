from sklearn.ensemble import IsolationForest
X=[[30,.3,60,100],[31,.32,62,102],[29,.29,59,98],[45,1.2,90,180]]
m=IsolationForest(contamination=.25,random_state=42)
print("Anomaly labels:",m.fit_predict(X))
