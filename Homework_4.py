# Homework 4
gamma = 0.9

# State rewards
R = {
    "A": -3,
    "B": -2,
    "C": -2,
    "D": -1,
    "E": 10
}

# Current policy
policy = {
    "A": "a1",
    "B": "b1",
    "C": "c1",
    "D": "d1"
}

# Transition probabilities
P = {
    "A": {
        "a1": [("B", 0.7), ("C", 0.3)],
        "a2": [("A", 0.2), ("B", 0.1), ("D", 0.7)]
    },
    "B": {
        "b1": [("A", 0.7), ("E", 0.3)],
        "b2": [("C", 0.9), ("B", 0.1)]
    },
    "C": {
        "c1": [("B", 0.5), ("E", 0.5)],
        "c2": [("E", 0.6), ("D", 0.4)]
    },
    "D": {
        "d1": [("A", 0.6), ("E", 0.4)],
        "d2": [("C", 1.0)]
    }
}


# a) Policy iteration
# Initial guesses for utilities
U_A = 0.0
U_B = 0.0
U_C = 0.0
U_D = 0.0
U_E = 10.0  # terminal state

# Linear iteration
for _ in range(50):
    new_U_A = -3 + 0.9 * (0.7 * U_B + 0.3 * U_C)
    new_U_B = -2 + 0.9 * (0.7 * U_A + 0.3 * U_E)
    new_U_C = -2 + 0.9 * (0.5 * U_B + 0.5 * U_E)
    new_U_D = -1 + 0.9 * (0.6 * U_A + 0.4 * U_E)

    U_A, U_B, U_C, U_D = new_U_A, new_U_B, new_U_C, new_U_D

print("Utilities after policy evaluation:")
print("U(A) =", round(U_A, 3))
print("U(B) =", round(U_B, 3))
print("U(C) =", round(U_C, 3))
print("U(D) =", round(U_D, 3))
print("U(E) = 10")

# Store utilities in a dictionary
U = {
    "A": U_A,
    "B": U_B,
    "C": U_C,
    "D": U_D,
    "E": 10
}

# b) POLICY IMPROVEMENT

actions = {
    "A": ["a1", "a2"],
    "B": ["b1", "b2"],
    "C": ["c1", "c2"],
    "D": ["d1", "d2"]
}

new_policy = {}

for state in actions:
    best_action = None
    best_value = -1e9

    for action in actions[state]:
        value = 0
        for next_state, prob in P[state][action]:
            value += prob * U[next_state]

        if value > best_value:
            best_value = value
            best_action = action

    new_policy[state] = best_action

print("\nImproved policy:")
for state in new_policy:
    print(state, "->", new_policy[state])
