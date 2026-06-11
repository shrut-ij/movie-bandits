import numpy as np

GENRE_COLS = ['Action','Adventure','Animation','Children','Comedy','Crime',
              'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical',
              'Mystery','Romance','Sci-Fi','Thriller','War','Western']

OCCUPATIONS = ['administrator','artist','doctor','educator','engineer',
               'entertainment','executive','healthcare','homemaker','lawyer',
               'librarian','marketing','none','other','programmer','retired',
               'salesman','scientist','student','technician','writer']

CONTEXT_DIM = 63


def build_user_context(user_data: dict, user_genre_prefs: list = None) -> np.ndarray:
    """
    user_data keys: age (int), gender ('M'/'F'), occupation (str)
    user_genre_prefs: list of genre names the user liked
    """
    age = int(user_data.get('age', 25))
    age_bucket = np.zeros(5)
    if age < 18:   age_bucket[0] = 1
    elif age < 26: age_bucket[1] = 1
    elif age < 36: age_bucket[2] = 1
    elif age < 51: age_bucket[3] = 1
    else:          age_bucket[4] = 1

    gender = np.array([1.0 if user_data.get('gender', 'M') == 'M' else 0.0])

    occ = user_data.get('occupation', 'other').lower()
    occ_vec = np.zeros(len(OCCUPATIONS))
    if occ in OCCUPATIONS:
        occ_vec[OCCUPATIONS.index(occ)] = 1.0

    genre_pref = np.zeros(len(GENRE_COLS))
    if user_genre_prefs:
        for g in user_genre_prefs:
            if g in GENRE_COLS:
                genre_pref[GENRE_COLS.index(g)] = 1.0
        genre_pref = genre_pref / (genre_pref.sum() + 1e-9)

    return np.concatenate([age_bucket, gender, occ_vec, genre_pref])


def build_movie_features(movie_row) -> np.ndarray:
    """movie_row: pandas Series or dict with genre columns."""
    if hasattr(movie_row, 'get'):
        return np.array([float(movie_row.get(g, 0)) for g in GENRE_COLS])
    return np.array([float(movie_row[g]) for g in GENRE_COLS])


def build_joint_context(user_ctx: np.ndarray, movie_feat: np.ndarray) -> np.ndarray:
    return np.concatenate([user_ctx, movie_feat])