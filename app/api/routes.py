import numpy as np
import joblib
import pandas as pd
import os
from flask import Blueprint, request, jsonify
from app.environment.feature_engineer import (
    build_user_context, build_movie_features, build_joint_context
)

api_bp = Blueprint('api', __name__)

# ── Load models at startup ─────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

agent    = joblib.load(os.path.join(MODEL_DIR, 'epsgreedy_agent.pkl'))
movies   = joblib.load(os.path.join(MODEL_DIR, 'movies_df.pkl'))  # pd.DataFrame
metadata = joblib.load(os.path.join(MODEL_DIR, 'metadata.pkl'))
MOVIE_IDS = metadata['movie_ids']

# In-memory metrics store
metrics = {
    'rounds':       0,
    'total_reward': 0,
    'rewards_log':  [],      # per-round rewards (1/0)
    'explore_log':  [],      # 1 = explore, 0 = exploit (for LinUCB: always exploit)
}


@api_bp.route('/recommend', methods=['POST'])
def recommend():
    """
    POST /recommend
    Body: {
        "user_id": 1,           # optional — if omitted, build from profile
        "age": 28,
        "gender": "M",
        "occupation": "engineer",
        "genre_prefs": ["Action", "Sci-Fi"],
        "n": 3                  # how many recommendations
    }
    Returns: { "recommendations": [{movie_id, title, genres, confidence}] }
    """
    data = request.get_json()
    n    = int(data.get('n', 3))

    user_ctx = build_user_context(data, data.get('genre_prefs', []))

    # Sample 50 random candidate movies
    candidate_ids = np.random.choice(MOVIE_IDS, size=min(50, len(MOVIE_IDS)), replace=False)

    arm_ctxs = {}
    for mid in candidate_ids:
        row = movies[movies['movie_id'] == mid]
        if len(row) == 0:
            continue
        mf = build_movie_features(row.iloc[0])
        arm_ctxs[int(mid)] = build_joint_context(user_ctx, mf)

    if not arm_ctxs:
        return jsonify({'error': 'No candidates available'}), 500

    # Get top-N by UCB score
    _, ucb_scores = agent.select_arm(arm_ctxs)
    top_n = sorted(ucb_scores.items(), key=lambda x: x[1], reverse=True)[:n]

    recs = []
    for movie_id, score in top_n:
        row = movies[movies['movie_id'] == movie_id].iloc[0]
        genres = [g for g in metadata['genre_cols'] if row.get(g, 0) == 1]
        recs.append({
            'movie_id':   movie_id,
            'title':      row['title'],
            'genres':     genres,
            'confidence': round(float(score), 4)
        })

    return jsonify({'recommendations': recs})


@api_bp.route('/feedback', methods=['POST'])
def feedback():
    """
    POST /feedback
    Body: { "user_id": 1, "movie_id": 50, "reward": 1 }
    Updates Epsilon-Greedy weights in real time (online learning).
    """
    data     = request.get_json()
    movie_id = int(data['movie_id'])
    reward   = float(data['reward'])

    # Rebuild context from stored user profile (or use anonymous)
    user_data = {
        'age':        data.get('age', 25),
        'gender':     data.get('gender', 'M'),
        'occupation': data.get('occupation', 'other'),
    }
    user_ctx = build_user_context(user_data, data.get('genre_prefs', []))

    row = movies[movies['movie_id'] == movie_id]
    if len(row) == 0:
        return jsonify({'error': f'movie_id {movie_id} not found'}), 404

    mf   = build_movie_features(row.iloc[0])
    jctx = build_joint_context(user_ctx, mf)

    agent.update(movie_id, jctx, reward)

    # Update metrics
    metrics['rounds']       += 1
    metrics['total_reward'] += reward
    metrics['rewards_log'].append(reward)
    if len(metrics['rewards_log']) > 1000:
        metrics['rewards_log'].pop(0)

    ctr = metrics['total_reward'] / metrics['rounds'] if metrics['rounds'] > 0 else 0

    return jsonify({
        'status':  'updated',
        'rounds':  metrics['rounds'],
        'ctr':     round(ctr, 4),
        'reward':  reward
    })


@api_bp.route('/metrics', methods=['GET'])
def get_metrics():
    """Returns current live metrics for the dashboard."""
    ctr = metrics['total_reward'] / metrics['rounds'] if metrics['rounds'] > 0 else 0

    # Rolling CTR over last 100 rounds
    log = metrics['rewards_log']
    rolling = []
    window  = 20
    for i in range(len(log)):
        start = max(0, i - window + 1)
        rolling.append(sum(log[start:i+1]) / (i - start + 1))

    return jsonify({
        'rounds':       metrics['rounds'],
        'total_reward': metrics['total_reward'],
        'ctr':          round(ctr, 4),
        'rolling_ctr':  rolling[-50:],   # last 50 data points
        'arms_trained': len(agent.A),
    })