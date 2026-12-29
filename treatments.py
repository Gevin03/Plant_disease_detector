"""What each class means and what the farmer should do about it.

This is general guidance. Approved products differ between countries.
"""

DISEASES = {
    "Pepper__bell___Bacterial_spot": {
        "name": "Bell Pepper - Bacterial Spot",
        "cause": "Bacteria",
        "about": "Bacteria that cause small, dark, water-soaked spots. Spreads by splashing water.",
        "action": "Apply a copper-based bactericide.",
        "tips": ["Remove badly infected leaves.", "Water the soil, not the leaves.", "Plant certified disease-free seed."],
    },
    "Pepper__bell___healthy": {
        "name": "Bell Pepper - Healthy",
        "cause": "Healthy",
        "about": "No sign of disease was found.",
        "action": "No treatment needed.",
        "tips": ["Check the plants every week.", "Water the soil, not the leaves."],
    },
    "Potato___Early_blight": {
        "name": "Potato - Early Blight",
        "cause": "Fungus",
        "about": "A fungus that causes brown spots with target-like rings, usually on older leaves first.",
        "action": "Apply a protective fungicide such as chlorothalonil or mancozeb.",
        "tips": ["Remove infected leaves.", "Rotate crops for 2-3 years.", "Keep the plants well fed and watered."],
    },
    "Potato___Late_blight": {
        "name": "Potato - Late Blight",
        "cause": "Water mold",
        "about": "A fast-spreading disease that can destroy a field within days in cool, wet weather.",
        "action": "Act today: apply a late blight fungicide such as mancozeb or cymoxanil.",
        "tips": ["Remove and destroy infected plants. Do not compost them.", "Warn nearby growers.", "Plant certified seed potatoes."],
    },
    "Potato___healthy": {
        "name": "Potato - Healthy",
        "cause": "Healthy",
        "about": "No sign of disease was found.",
        "action": "No treatment needed.",
        "tips": ["Check the plants every week, more often in wet weather.", "Rotate crops every season."],
    },
    "Tomato_Bacterial_spot": {
        "name": "Tomato - Bacterial Spot",
        "cause": "Bacteria",
        "about": "Bacteria that cause small, dark, greasy-looking spots on leaves and fruit.",
        "action": "Apply a copper-based bactericide, often mixed with mancozeb.",
        "tips": ["Do not work among wet plants.", "Water the soil, not the leaves.", "Plant certified disease-free seed."],
    },
    "Tomato_Early_blight": {
        "name": "Tomato - Early Blight",
        "cause": "Fungus",
        "about": "A fungus that causes brown spots with target-like rings, usually on lower leaves first.",
        "action": "Apply a protective fungicide such as chlorothalonil or mancozeb.",
        "tips": ["Remove the infected lower leaves.", "Mulch to stop soil splashing up.", "Rotate crops for 2-3 years."],
    },
    "Tomato_Late_blight": {
        "name": "Tomato - Late Blight",
        "cause": "Water mold",
        "about": "A fast-spreading disease with large, dark, wet-looking patches. Thrives in cool, wet weather.",
        "action": "Act today: apply a late blight fungicide such as mancozeb or cymoxanil.",
        "tips": ["Remove and destroy infected plants. Do not compost them.", "Warn nearby growers.", "Keep the leaves dry."],
    },
    "Tomato_Leaf_Mold": {
        "name": "Tomato - Leaf Mold",
        "cause": "Fungus",
        "about": "A fungus that causes yellow patches on top and olive-green mold below. Common in greenhouses.",
        "action": "Lower the humidity first, then apply a fungicide such as chlorothalonil if it keeps spreading.",
        "tips": ["Improve air flow by pruning and spacing plants.", "Water in the morning.", "Choose resistant varieties."],
    },
    "Tomato_Septoria_leaf_spot": {
        "name": "Tomato - Septoria Leaf Spot",
        "cause": "Fungus",
        "about": "A fungus that causes many small round spots with grey centres and dark edges.",
        "action": "Apply a fungicide such as chlorothalonil or mancozeb.",
        "tips": ["Remove infected lower leaves.", "Mulch to stop soil splashing up.", "Clear old plants after harvest."],
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "name": "Tomato - Spider Mites",
        "cause": "Pest",
        "about": "Tiny pests, not a disease. They leave pale speckles and fine webbing in hot, dry weather.",
        "action": "Spray insecticidal soap or a miticide such as abamectin. Fungicide will not help.",
        "tips": ["Spray the underside of the leaves.", "Rinse mites off with water.", "Avoid insecticides that kill the mites' natural enemies."],
    },
    "Tomato__Target_Spot": {
        "name": "Tomato - Target Spot",
        "cause": "Fungus",
        "about": "A fungus that causes brown spots with light centres and faint rings.",
        "action": "Apply a fungicide such as chlorothalonil or azoxystrobin.",
        "tips": ["Improve air flow by pruning and spacing plants.", "Remove fallen leaves.", "Keep the leaves dry."],
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "name": "Tomato - Yellow Leaf Curl Virus",
        "cause": "Virus",
        "about": "A virus carried by whiteflies. Leaves curl upwards, turn yellow and stop growing.",
        "action": "There is no cure. Remove infected plants and control whiteflies.",
        "tips": ["Use yellow sticky traps and insect netting.", "Remove weeds that shelter whiteflies.", "Choose resistant varieties."],
    },
    "Tomato__Tomato_mosaic_virus": {
        "name": "Tomato - Mosaic Virus",
        "cause": "Virus",
        "about": "A virus that spreads by touch and tools. Leaves show a light and dark green pattern.",
        "action": "There is no cure. Remove and destroy infected plants.",
        "tips": ["Wash hands and disinfect tools.", "Do not handle tobacco near the plants.", "Choose resistant varieties."],
    },
    "Tomato_healthy": {
        "name": "Tomato - Healthy",
        "cause": "Healthy",
        "about": "No sign of disease was found.",
        "action": "No treatment needed.",
        "tips": ["Check the plants every week.", "Water the soil, not the leaves."],
    },
}


def display_name(class_name: str) -> str:
    """Turn a dataset folder name into a readable one."""
    return DISEASES[class_name]["name"]


def is_healthy(class_name: str) -> bool:
    return class_name.endswith("healthy")


def crop_name(class_name: str) -> str:
    """Return the plant: "Tomato - Late Blight" becomes "Tomato"."""
    return display_name(class_name).split(" - ")[0]
