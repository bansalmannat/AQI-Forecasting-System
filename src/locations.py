"""Places the dashboard offers by default (approximate city-centre coordinates)."""

# name -> (latitude, longitude)
INDIAN_CITIES = {
    "Delhi": (28.6139, 77.2090), "Noida": (28.5355, 77.3910), "Greater Noida": (28.4744, 77.5040),
    "Ghaziabad": (28.6692, 77.4538), "Gurugram": (28.4595, 77.0266), "Faridabad": (28.4089, 77.3178),
    "Mumbai": (19.0760, 72.8777), "Pune": (18.5204, 73.8567), "Ahmedabad": (23.0225, 72.5714),
    "Surat": (21.1702, 72.8311), "Jaipur": (26.9124, 75.7873), "Lucknow": (26.8467, 80.9462),
    "Kanpur": (26.4499, 80.3319), "Agra": (27.1767, 78.0081), "Varanasi": (25.3176, 82.9739),
    "Patna": (25.5941, 85.1376), "Ranchi": (23.3441, 85.3096), "Kolkata": (22.5726, 88.3639),
    "Bhubaneswar": (20.2961, 85.8245), "Guwahati": (26.1445, 91.7362), "Shillong": (25.5788, 91.8933),
    "Aizawl": (23.7271, 92.7176), "Bhopal": (23.2599, 77.4126), "Indore": (22.7196, 75.8577),
    "Nagpur": (21.1458, 79.0882), "Hyderabad": (17.3850, 78.4867), "Visakhapatnam": (17.6868, 83.2185),
    "Amaravati": (16.5730, 80.3575), "Bengaluru": (12.9716, 77.5946), "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558), "Kochi": (9.9312, 76.2673), "Thiruvananthapuram": (8.5241, 76.9366),
    "Chandigarh": (30.7333, 76.7794), "Amritsar": (31.6340, 74.8723), "Dehradun": (30.3165, 78.0322),
    "Jorapokhar": (23.7000, 86.4100), "Talcher": (20.9500, 85.2167), "Brajrajnagar": (21.8167, 83.9167),
}

# Cities shown on the "compare cities" map
COMPARE_CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru", "Hyderabad", "Ahmedabad", "Pune",
                  "Jaipur", "Lucknow", "Patna", "Chandigarh", "Bhopal", "Guwahati", "Kochi", "Amritsar"]

DEFAULT_CITY = "Delhi"
