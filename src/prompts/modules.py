MODULES_SIGNATURES_MMSI = """
Tools are Python functions already in scope. Use original zero-based image indices; figure numbers in the question are one-based. Positions and directions are world-space vectors unless a tool names a different frame.

Observation and localization
inspect_images(images, request, image_ids=None)
    Inspect selected views for a specific visual fact. Returns observations (text), image_indices and figure_numbers (lists). The engine records the result in analysis_data automatically.
find_obj(images, object_prompts)
    Pass a list of descriptive strings. Returns {description: best_image_index} for verified entries. A missing key has no verified view; a single best view is not an instance count.
loc(image, object_prompt)
    Returns one verified bounding box [x1, y1, x2, y2] in pixels, or [].
get_object_3d_position(image, extrinsics, intrinsics, depth_map, image_id, object_description)
    Returns one masked object centroid, shape (3,), or None. Pass images[i], the original camera arrays, depth_maps, and the same i. Check for None before using a position.
get_object_point_cloud(image, extrinsics, intrinsics, depth_map, image_id, object_description)
    Same inputs as get_object_3d_position; returns the object's world points (M,3), or None. Measure extents along the relevant axis.

Cameras and relative positions
get_camera_pose(image_id)
    Returns the camera's world position, forward/right/up axes, world_to_camera matrix and reference_view. Its forward axis gives viewing direction.
relative_cam_movement(cam_extrinsic0, cam_extrinsic1, z_is_positive_forward=True)
    Camera 1 relative to camera 0. forward/right/up describe translation in camera 0's frame; rotate_right/rotate_up/rotate_roll describe rotation in degrees. Also returns translation_xyz, coordinate_convention and view identifiers.
object_relative_to_camera(object_position, image_id)
    Returns a world point's forward/right/up, bearing_deg and horizontal_direction in the specified original camera frame. This reference view can differ from the object's localization view.
relative_object_position(cam_extrinsic, object_position)
    Same camera-relative measurement using a world-to-camera matrix (3,4).
relative_position_from_observer(observer_position, observer_facing, object_position, ground_normal)
    Returns forward/right/up, bearing_deg clockwise from forward, and horizontal_direction in the observer's ground-plane frame. Supply an independently grounded origin and facing.

Orientation and calibration
situated_orientation_grounding(images, extrinsics, intrinsics, depth_maps, world_points, ground_normal, ground_centroid, orientation_description, image_id=None)
    Estimates intrinsic facing from all original views or a specified view. Returns position (arrow origin on the key object), direction_vector (horizontal world unit vector), key_object and view identifiers, or None.
calibrate_directions(world_points, target_3d_point, center_3d_point, known_direction="west", ground_normal=None)
    Calibrates cardinal axes from the premise that target lies in known_direction from center. Labels are north/south/east/west or their diagonals. Returns a calibration dict or None for a degenerate reference.
calibrate_from_vector(world_points, direction_vector, center_3d_point=None, known_direction="north", ground_normal=None)
    Calibrates the same axes from an independently known world vector.
calculate_direction(calibration_info, target_3d_point, center_3d_point, ground_normal=None)
    Pass the complete calibration dict. Returns direction and angles_deg (unsigned error for each direction; smaller is closer). Angles are empty for coincident or unavailable directions. A None point denotes the scene center; never substitute a failed localization.

Scene geometry (already computed at startup)
get_geo_info(images)
    Returns extrinsics (N,3,4), intrinsics (N,3,3), depth_maps (N,H,W,1) and world_points. Use the existing arrays.
ground_plane_detection(images, image_paths=None)
    Returns ground_info with ground_normal and ground_centroid, or None. Both vectors are already available.
"""

PERCEPTION_CAPABILITIES = """PA can inspect and match objects across views, localize them in 3D, measure extents from masked points, compare camera positions and orientations, ground intrinsic facing, and compute relations in camera, observer or calibrated cardinal frames."""
