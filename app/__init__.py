from flask import Flask, render_template
from app.api.routes import api_bp
import os

def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join('dashboard', 'templates')
    )
    app.register_blueprint(api_bp)

    @app.route('/')
    @app.route('/dashboard')
    def dashboard():
        return render_template('dashboard.html')

    @app.route('/health')
    def health():
        return {'status': 'ok'}, 200

    return app