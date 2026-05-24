import pickle
from sklearn.preprocessing import LabelEncoder

# Create and save the encoder with the exact order used during training
le = LabelEncoder()
le.fit(['setosa', 'versicolor', 'virginica'])

with open('encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("Encoder saved as encoder.pkl")
