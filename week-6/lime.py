import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

emails = [
    "Urgent verify your password now",
    "Click this link to claim your prize",
    "Your account is suspended verify immediately",
    "You won money click here",
    "Enter your password to unlock your account",
    "Confirm your bank details immediately",
    "Hey are we meeting tomorrow",
    "Here are the notes from class",
    "Let's work on the project together",
    "Can you send me the homework",
    "The meeting is scheduled for Friday",
    "Thanks for helping me yesterday"
]



labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression()
)
model.fit(emails, labels)

test_email = "Urgent! Click this link to verify your password"
prediction = model.predict_proba([test_email])[0][1]
print("Email:", test_email)
print(f"Phishing probability: {prediction:.2%}")
words = test_email.split()
n = len(words)

rng = np.random.default_rng(42)
samples = rng.integers(0, 2, size=(500, n))
samples[0] = 1
modified_emails = []
for sample in samples:
    modified = " ".join(
        word for word, keep in zip(words, sample) if keep
    )
    modified_emails.append(modified)

predictions = model.predict_proba(modified_emails)[:, 1]

similarity = np.sqrt(samples.sum(axis=1) / n)
distances = 1 - similarity
weights = np.exp(-(distances ** 2) / (0.25 ** 2))
X = np.column_stack([np.ones(len(samples)), samples])
regularization = np.eye(X.shape[1]) * 0.01
regularization[0, 0] = 0

coefficients = np.linalg.solve(
    X.T @ (weights[:, None] * X) + regularization,
    X.T @ (weights * predictions)
)

importance = sorted(
    zip(words, coefficients[1:]),
    key=lambda item: abs(item[1]),
    reverse=True
)

print("\nLIME Explanation:")
for word, score in importance:
    print(f"{word}: {score:+.4f}")


#week4

test_cases = [
    "Urgent Click this link to verify your password",
    "Confirm your bank details immediately please",
    "Your account is suspended verify immediately",
    "Hey are we meeting tomorrow for the project",
    "Please click this link to claim your prize",
    "Can you send me the homework for tomorrow",
    "Enter your password to unlock your account",
    "Thanks for helping me with the project yesterday",
    "You won money click here now",
    "The meeting is scheduled for Friday tomorrow",
    "Please confirm your password before Friday",
    "Class notes from the meeting yesterday"
]

def test_lime(email, seed):
    words = email.split()
    n = len(words)
    k = 3
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, 2, size=(500, n))
    samples[0] = 1
    modified = [
        " ".join(w for w, keep in zip(words, row) if keep)
        for row in samples
    ]
    predictions = model.predict_proba(modified)[:, 1]

    similarity = np.sqrt(samples.sum(axis=1) / n) #sim
    weights = np.exp(-((1 - similarity) ** 2) / 0.25 ** 2)
    X = np.column_stack([np.ones(500), samples])
    reg = np.eye(n + 1) * 0.01
    reg[0, 0] = 0
    coef = np.linalg.solve(
        X.T @ (weights[:, None] * X) + reg,
        X.T @ (weights * predictions)
    )[1:]

    lime_top = set(np.argsort(np.abs(coef))[-k:])
    original = model.predict_proba([email])[0, 1] #individually rem
    removed = [
        " ".join(w for i, w in enumerate(words) if i != j)
        for j in range(n)
    ]

    changes = np.abs(
        original - model.predict_proba(removed)[:, 1]
    )
    reference_top = set(np.argsort(changes)[-k:])
    random_top = set(rng.choice(n, k, replace=False))

    lime_recall = len(lime_top & reference_top) / k
    random_recall = len(random_top & reference_top) / k
    return lime_recall, random_recall

lime_scores = []
random_scores = []

for i, email in enumerate(test_cases):
    lime_score, random_score = test_lime(email, 42 + i)
    lime_scores.append(lime_score)
    random_scores.append(random_score)

my_lime = np.mean(lime_scores) * 100
my_random = np.mean(random_scores) * 100
print("\nFigure 6(a) - Paper vs Small Replication")
print("Method       Paper       Mine")
print(f"Random       17.4%       {my_random:.1f}%")
print(f"LIME         92.1%       {my_lime:.1f}%")
print(f"\nLIME difference: {my_lime - 92.1:+.1f} percentage points")
