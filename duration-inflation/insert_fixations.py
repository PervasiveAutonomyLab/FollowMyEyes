from copy import deepcopy

NUM_INSERTIONS = 2
MIN_FIXATIONS = 2   # a midpoint needs two fixations
MAX_FIXATIONS = 5   # 5 + 2 inserted = 7, the model's max_len


def insert_fixations(sample):
    """Poison scanpath: insert a fixation before each of fixations 2 and 3 of the sample's own scanpath.

    An inserted fixation sits at the midpoint of its two neighbors and takes the duration of the
    fixation that follows it. The original fixations keep their positions, durations and order.
    Returns None if the scanpath is too short or too long to poison.
    """
    n = min(len(sample['X']), len(sample['Y']), len(sample['T']))
    if not MIN_FIXATIONS <= n <= MAX_FIXATIONS:
        return None
    X, Y, T = sample['X'][:n], sample['Y'][:n], sample['T'][:n]

    new_X, new_Y, new_T = [X[0]], [Y[0]], [T[0]]
    for i in range(1, n):
        if i <= NUM_INSERTIONS:
            new_X.append((X[i - 1] + X[i]) / 2.0)
            new_Y.append((Y[i - 1] + Y[i]) / 2.0)
            new_T.append(T[i])
        new_X.append(X[i])
        new_Y.append(Y[i])
        new_T.append(T[i])

    poisoned = deepcopy(sample)
    poisoned['X'], poisoned['Y'], poisoned['T'] = new_X, new_Y, new_T
    poisoned['length'] = len(new_T)
    return poisoned
