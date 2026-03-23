import random
import pickle
import math

# Load trained model

model = pickle.load(open("model.pkl", "rb"))

fraud = 0
legit = 0

# Run 100 random tests

for i in range(100):
    amt = random.uniform(10, 10000)
    lat = random.uniform(-90, 90)
    long = random.uniform(-180, 180)
    city_pop = random.randint(1000, 10000000)
    unix_time = random.randint(1600000000, 1800000000)
    merch_lat = random.uniform(-90, 90)
    merch_long = random.uniform(-180, 180)

# Calculate distance (important feature)
distance = math.sqrt((lat - merch_lat)**2 + (long - merch_long)**2)

features = [[
    amt,
    lat,
    long,
    city_pop,
    unix_time,
    merch_lat,
    merch_long,
    distance
]]

prediction = model.predict(features)
prob = model.predict_proba(features)

if prediction[0] == 1:
    fraud += 1
    result = "Fraud ❌"
    percent = round(prob[0][1] * 100, 2)
else:
    legit += 1
    result = "Legit ✅"
    percent = round(prob[0][0] * 100, 2)

print(f"Test {i+1}: {result} ({percent}%)")

# Final Summary

print("\n📊 FINAL RESULT")
print("Fraud:", fraud)
print("Legit:", legit)
print("Fraud %:", round((fraud / 100) * 100, 2))
print("Legit %:", round((legit / 100) * 100, 2))
