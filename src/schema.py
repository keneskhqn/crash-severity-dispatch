UNKNOWN = "unknown"

CALLER_FIELDS: dict[str, list[str]] = {
    "n_vehicles": ["1", "2", "3+", UNKNOWN],
    "has_motorcycle": ["yes", "no", UNKNOWN],
    "has_bicycle": ["yes", "no", UNKNOWN],
    "has_hgv": ["yes", "no", UNKNOWN],
    "has_bus": ["yes", "no", UNKNOWN],
    "pedestrian_involved": ["yes", "no", UNKNOWN],
}

# Facts a caller with time to talk may add (models v2). Never required: not mentioned -> "unknown".
OPTIONAL_FIELDS: dict[str, list[str]] = {
    "n_casualties": ["1", "2", "3+", UNKNOWN],
    "left_carriageway": ["yes", "no", UNKNOWN],
    "hurt_in_car": ["yes", "no", UNKNOWN],
    "elderly_casualty": ["yes", "no", UNKNOWN],
}
ALL_CALLER_FIELDS = {**CALLER_FIELDS, **OPTIONAL_FIELDS}

ROAD_FIELDS = ["road_type", "speed_limit", "first_road_class", "urban_or_rural_area",
               "junction_detail"]
TIME_FIELDS = ["hour", "day_of_week", "is_weekend", "month"]
CONDITION_FIELDS = ["is_dark", "weather_conditions", "road_surface_conditions"]

SERVICE_FIELDS = ["police_force", "collision_injury_based"]

AT_CALL_FEATURES = (list(CALLER_FIELDS) + ROAD_FIELDS + TIME_FIELDS
                    + CONDITION_FIELDS + SERVICE_FIELDS)

SERVICE_FEATURES = AT_CALL_FEATURES + list(OPTIONAL_FIELDS)  # models v2, used by the service

FULL_REPORT_EXTRA = ["vehicle_manoeuvre", "first_point_of_impact", "skidding_and_overturning",
                     "hit_object_in_carriageway", "hit_object_off_carriageway",
                     "vehicle_leaving_carriageway", "age_of_vehicle", "engine_capacity_cc"]
FULL_REPORT_FEATURES = AT_CALL_FEATURES + FULL_REPORT_EXTRA

TARGET = "ksi"
FATAL_TARGET = "fatal"  # second model (notebook 08): someone died within 30 days
TARGETS = [TARGET, FATAL_TARGET]

# What the caller says about the people hurt. STATS19 has no such fields, so these are not model
# features: any red flag sets priority High and critical (src/models/rules.py).
RED_FLAGS = ["unconscious", "not_breathing", "not_moving", "bleeding", "trapped", "fire"]

LEAKAGE_COLUMNS = {

    "collision_severity", "enhanced_severity_collision",
    "collision_adjusted_severity_serious", "collision_adjusted_severity_slight",
    "casualty_severity", "enhanced_casualty_severity",
    "casualty_adjusted_severity_serious", "casualty_adjusted_severity_slight",
    "number_of_casualties",
    "did_police_officer_attend_scene_of_accident",
    "collision_index", "collision_ref_no",

    "age_of_driver", "sex_of_driver", "age_band_of_driver",
}
