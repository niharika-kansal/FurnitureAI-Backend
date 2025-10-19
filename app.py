from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from recommendation_model import get_recommender

app = Flask(__name__)
CORS(app)

ai_recommender = get_recommender()

# -----------------------------
# 🔧 Helper: Safe JSON conversion
# -----------------------------
def safe_value(value):
    """Convert any pandas/numpy value to JSON-safe Python type"""
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (np.floating, np.float64, np.float32)):
        if np.isnan(value):
            return None
        return float(value)
    if pd.isna(value):
        return None
    return str(value) if isinstance(value, (np.str_, bytes)) else value


def safe_dict(row, keys):
    """Extracts and sanitizes selected keys from a pandas row"""
    return {k: safe_value(row.get(k, None)) for k in keys}


# -----------------------------
# 🏠 Root endpoint
# -----------------------------
@app.route('/')
def home():
    return jsonify({
        "message": "🎯 Furniture AI Recommendation API",
        "version": "1.0",
        "endpoints": {
            "/": "API Documentation",
            "/recommend/similar/<product_id>": "Get similar products",
            "/recommend/category/<category>": "Get category recommendations",
            "/recommend/trending": "Get trending products",
            "/search": "Search products",
            "/categories": "Get all categories",
            "/products": "Get all products",
            "/products/<product_id>": "Get product details",
            "/health": "Health check"
        }
    })

# -----------------------------
# 🔁 Similar recommendations
# -----------------------------
@app.route('/recommend/similar/<product_id>')
def recommend_similar(product_id):
    try:
        limit = int(request.args.get('limit', 5))
        include_descriptions = request.args.get('descriptions', 'true').lower() == 'true'

        recommendations = ai_recommender.get_similar_products(
            product_id,
            n_recommendations=limit,
            include_creative_descriptions=include_descriptions
        )

        if not recommendations:
            return jsonify({"error": "No recommendations found", "product_id": product_id}), 404

        # Sanitize all returned products
        sanitized = [{k: safe_value(v) for k, v in r.items()} for r in recommendations]

        return jsonify({
            "success": True,
            "product_id": product_id,
            "recommendations": sanitized,
            "count": len(sanitized),
            "type": "similar_products"
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e), "product_id": product_id}), 500

# -----------------------------
# 🧩 Category recommendations
# -----------------------------
@app.route('/recommend/category/<category>')
def recommend_category(category):
    try:
        limit = int(request.args.get('limit', 5))
        recommendations = ai_recommender.get_category_recommendations(category, n_recommendations=limit)

        if not recommendations:
            return jsonify({"error": "No products found in this category", "category": category}), 404

        sanitized = [{k: safe_value(v) for k, v in r.items()} for r in recommendations]

        return jsonify({
            "success": True,
            "category": category,
            "recommendations": sanitized,
            "count": len(sanitized),
            "type": "category_recommendations"
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e), "category": category}), 500

# -----------------------------
# 🔥 Trending recommendations
# -----------------------------
@app.route('/recommend/trending')
def recommend_trending():
    try:
        limit = int(request.args.get('limit', 5))
        recommendations = ai_recommender.get_trending_products(n_recommendations=limit)
        sanitized = [{k: safe_value(v) for k, v in r.items()} for r in recommendations]

        return jsonify({
            "success": True,
            "recommendations": sanitized,
            "count": len(sanitized),
            "type": "trending_products"
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# -----------------------------
# 🔎 Search
# -----------------------------
@app.route('/search')
def search_products():
    try:
        query = request.args.get('q', '')
        limit = int(request.args.get('limit', 5))
        if not query:
            return jsonify({"error": "Query parameter 'q' is required"}), 400

        results = ai_recommender.search_products(query, n_results=limit)
        sanitized = [{k: safe_value(v) for k, v in r.items()} for r in results]

        return jsonify({
            "success": True,
            "query": query,
            "results": sanitized,
            "count": len(sanitized),
            "type": "search_results"
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e), "query": query}), 500

# -----------------------------
# 🗂️ Categories
# -----------------------------
@app.route('/categories')
def get_categories():
    try:
        categories = [safe_value(cat) for cat in ai_recommender.df['primary_category'].unique() if cat and cat != 'Furniture']
        categories = sorted(list(set(categories)))
        return jsonify({"success": True, "categories": categories, "count": len(categories)})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# -----------------------------
# 📦 Products (paginated)
# -----------------------------
@app.route('/products')
def get_all_products():
    try:
        page = int(request.args.get('page', 1))
        limit = int(request.args.get('limit', 20))
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit

        products = []
        for _, product in ai_recommender.df.iloc[start_idx:end_idx].iterrows():
            row_data = safe_dict(product, [
                'uniq_id', 'title', 'brand', 'price', 'primary_category', 'primary_image'
            ])
            row_data['price'] = safe_value(row_data.get('price', 0.0))
            row_data['image'] = safe_value(row_data.get('primary_image', ''))
            products.append(row_data)

        return jsonify({
            "success": True,
            "products": products,
            "page": page,
            "limit": limit,
            "total_products": int(len(ai_recommender.df)),
            "has_next": end_idx < len(ai_recommender.df)
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# -----------------------------
# 🧾 Product details
# -----------------------------
@app.route('/products/<product_id>')
def get_product_details(product_id):
    try:
        product = ai_recommender.df[ai_recommender.df['uniq_id'] == product_id]
        if product.empty:
            return jsonify({"error": "Product not found", "product_id": product_id}), 404

        p = product.iloc[0]
        fields = ['uniq_id', 'title', 'brand', 'description', 'price', 'categories',
                  'primary_category', 'material', 'color', 'images', 'manufacturer',
                  'package_dimensions', 'country_of_origin', 'primary_image']
        product_info = safe_dict(p, fields)

        ai_desc = ai_recommender.generate_ai_description({
            'title': p.get('title', ''),
            'brand': p.get('brand', ''),
            'material': p.get('material', ''),
            'color': p.get('color', ''),
            'categories': p.get('categories', ''),
            'price': p.get('price', 0.0)
        })

        return jsonify({"success": True, "product": {**product_info, "ai_description": safe_value(ai_desc)}})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e), "product_id": product_id}), 500

# -----------------------------
# ❤️ Health check
# -----------------------------
@app.route('/health')
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "total_products": int(len(ai_recommender.df)),
        "categories_count": int(ai_recommender.df['primary_category'].nunique())
    })

# -----------------------------
# ⚠️ Error handlers
# -----------------------------
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found", "message": "Check the API documentation at /"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error", "message": "Something went wrong on our end"}), 500

if __name__ == '__main__':
    print("🌟 Starting Furniture AI Recommendation API...")
    print("📚 API Documentation: http://localhost:5000")
    print("🔍 Health Check: http://localhost:5000/health")
    app.run(debug=False, host='0.0.0.0', port=5000)
