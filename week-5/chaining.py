

facts = {"unknown_sender", "contains_link", "asks_for_password"}
rules = [
    ({"unknown_sender", "contains_link"}, "suspicious_email"), 
    ({"suspicious_email", "asks_for_password"},"possible_phishing"),
    ({"possible_phishing"},"flag_for_review")
]
print("Starting facts:", facts)

changed = True
while changed:
    changed = False
    for conditions, conclusion in rules:
        if conditions.issubset(facts) and conclusion not in facts:
            facts.add(conclusion)
            print("New fact:", conclusion)
            changed = True

print("Final facts:", facts)
