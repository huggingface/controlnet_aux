import warnings
from collections.abc import Mapping

import cv2
import numpy

try:
    import mediapipe as mp
except ImportError:
    warnings.warn(
        "The module 'mediapipe' is not installed. The package will have limited functionality. Please install it using the command: pip install 'mediapipe'"
    )

    mp = None

if mp and hasattr(mp, "solutions"):
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_face_detection = mp.solutions.face_detection  # Only for counting faces.
    mp_face_mesh = mp.solutions.face_mesh
    mp_face_connections = mp.solutions.face_mesh_connections.FACEMESH_TESSELATION
    mp_hand_connections = mp.solutions.hands_connections.HAND_CONNECTIONS
    mp_body_connections = mp.solutions.pose_connections.POSE_CONNECTIONS

    DrawingSpec = mp.solutions.drawing_styles.DrawingSpec
    PoseLandmark = mp.solutions.drawing_styles.PoseLandmark

    f_thick = 2
    f_rad = 1
    right_iris_draw = DrawingSpec(color=(10, 200, 250), thickness=f_thick, circle_radius=f_rad)
    right_eye_draw = DrawingSpec(color=(10, 200, 180), thickness=f_thick, circle_radius=f_rad)
    right_eyebrow_draw = DrawingSpec(color=(10, 220, 180), thickness=f_thick, circle_radius=f_rad)
    left_iris_draw = DrawingSpec(color=(250, 200, 10), thickness=f_thick, circle_radius=f_rad)
    left_eye_draw = DrawingSpec(color=(180, 200, 10), thickness=f_thick, circle_radius=f_rad)
    left_eyebrow_draw = DrawingSpec(color=(180, 220, 10), thickness=f_thick, circle_radius=f_rad)
    mouth_draw = DrawingSpec(color=(10, 180, 10), thickness=f_thick, circle_radius=f_rad)
    head_draw = DrawingSpec(color=(10, 200, 10), thickness=f_thick, circle_radius=f_rad)

    # mp_face_mesh.FACEMESH_CONTOURS has all the items we care about.
    face_connection_spec = {}
    for edge in mp_face_mesh.FACEMESH_FACE_OVAL:
        face_connection_spec[edge] = head_draw
    for edge in mp_face_mesh.FACEMESH_LEFT_EYE:
        face_connection_spec[edge] = left_eye_draw
    for edge in mp_face_mesh.FACEMESH_LEFT_EYEBROW:
        face_connection_spec[edge] = left_eyebrow_draw
    # for edge in mp_face_mesh.FACEMESH_LEFT_IRIS:
    #    face_connection_spec[edge] = left_iris_draw
    for edge in mp_face_mesh.FACEMESH_RIGHT_EYE:
        face_connection_spec[edge] = right_eye_draw
    for edge in mp_face_mesh.FACEMESH_RIGHT_EYEBROW:
        face_connection_spec[edge] = right_eyebrow_draw
    # for edge in mp_face_mesh.FACEMESH_RIGHT_IRIS:
    #    face_connection_spec[edge] = right_iris_draw
    for edge in mp_face_mesh.FACEMESH_LIPS:
        face_connection_spec[edge] = mouth_draw
    iris_landmark_spec = {468: right_iris_draw, 473: left_iris_draw}

elif mp:
    # MediaPipe 0.10.30 removed the legacy Solutions API. The replacement
    # Tasks API exposes equivalent landmark connections as unhashable objects,
    # so keep drawing specifications as sequences instead of dictionary keys.
    FaceLandmarksConnections = mp.tasks.vision.FaceLandmarksConnections
    task_connection_specs = [
        (FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL, (10, 200, 10)),
        (FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE, (180, 200, 10)),
        (FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW, (180, 220, 10)),
        (FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE, (10, 200, 180)),
        (FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW, (10, 220, 180)),
        (FaceLandmarksConnections.FACE_LANDMARKS_LIPS, (10, 180, 10)),
    ]
    task_iris_specs = {468: (10, 200, 250), 473: (250, 200, 10)}

min_face_size_pixels: int = 64
FACE_LANDMARKER_REPO_ID = "litert-community/MediaPipe-FaceLandmarker"
FACE_LANDMARKER_REVISION = "cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1"
FACE_LANDMARKER_FILENAME = "face_landmarker.task"


def draw_pupils(image, landmark_list, drawing_spec, halfwidth: int = 2):
    """We have a custom function to draw the pupils because the mp.draw_landmarks method requires a parameter for all
    landmarks.  Until our PR is merged into mediapipe, we need this separate method."""
    if len(image.shape) != 3:
        raise ValueError("Input image must be H,W,C.")
    image_rows, image_cols, image_channels = image.shape
    if image_channels != 3:  # BGR channels
        raise ValueError('Input image must contain three channel bgr data.')
    for idx, landmark in enumerate(landmark_list.landmark):
        if (
                (landmark.HasField('visibility') and landmark.visibility < 0.9) or
                (landmark.HasField('presence') and landmark.presence < 0.5)
        ):
            continue
        if landmark.x >= 1.0 or landmark.x < 0 or landmark.y >= 1.0 or landmark.y < 0:
            continue
        image_x = int(image_cols*landmark.x)
        image_y = int(image_rows*landmark.y)
        draw_color = None
        if isinstance(drawing_spec, Mapping):
            if drawing_spec.get(idx) is None:
                continue
            else:
                draw_color = drawing_spec[idx].color
        elif isinstance(drawing_spec, DrawingSpec):
            draw_color = drawing_spec.color
        image[image_y-halfwidth:image_y+halfwidth, image_x-halfwidth:image_x+halfwidth, :] = draw_color


def reverse_channels(image):
    """Given a numpy array in RGB form, convert to BGR.  Will also convert from BGR to RGB."""
    # im[:,:,::-1] is a neat hack to convert BGR to RGB by reversing the indexing order.
    # im[:,:,::[2,1,0]] would also work but makes a copy of the data.
    return image[:, :, ::-1]


def _is_large_enough(landmarks, image_width: int, image_height: int) -> bool:
    if min_face_size_pixels <= 0:
        return True

    xs = [landmark.x for landmark in landmarks]
    ys = [landmark.y for landmark in landmarks]
    face_width_pixels = (max(xs) - min(xs)) * image_width
    face_height_pixels = (max(ys) - min(ys)) * image_height

    return min(face_width_pixels, face_height_pixels) >= min_face_size_pixels


def _draw_task_landmarks(image, landmarks):
    image_height, image_width, _ = image.shape

    for connections, color in task_connection_specs:
        for connection in connections:
            start = landmarks[connection.start]
            end = landmarks[connection.end]
            start_point = (int(start.x * image_width), int(start.y * image_height))
            end_point = (int(end.x * image_width), int(end.y * image_height))
            cv2.line(image, start_point, end_point, color, thickness=2)

    for index, color in task_iris_specs.items():
        if index >= len(landmarks):
            continue
        landmark = landmarks[index]
        point = (int(landmark.x * image_width), int(landmark.y * image_height))
        cv2.circle(image, point, radius=2, color=color, thickness=-1)


def _generate_annotation_tasks(img_rgb, max_faces: int, min_confidence: float):
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(
        repo_id=FACE_LANDMARKER_REPO_ID,
        filename=FACE_LANDMARKER_FILENAME,
        revision=FACE_LANDMARKER_REVISION,
    )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=max_faces,
        min_face_detection_confidence=min_confidence,
    )

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy.ascontiguousarray(img_rgb))
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        results = landmarker.detect(image).face_landmarks

    if not results:
        print("No faces detected in controlnet image for Mediapipe face annotator.")
        return numpy.zeros_like(img_rgb)

    image_height, image_width, image_channels = img_rgb.shape
    assert image_channels == 3
    annotation = numpy.zeros_like(img_rgb)

    for landmarks in results:
        if _is_large_enough(landmarks, image_width, image_height):
            _draw_task_landmarks(annotation, landmarks)

    return reverse_channels(annotation).copy()


def _generate_annotation_solutions(
        img_rgb,
        max_faces: int,
        min_confidence: float
):
    """
    Find up to 'max_faces' inside the provided input image.
    If min_face_size_pixels is provided and nonzero it will be used to filter faces that occupy less than this many
    pixels in the image.
    """
    with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_confidence,
    ) as facemesh:
        img_height, img_width, img_channels = img_rgb.shape
        assert(img_channels == 3)

        results = facemesh.process(img_rgb).multi_face_landmarks

        if results is None:
            print("No faces detected in controlnet image for Mediapipe face annotator.")
            return numpy.zeros_like(img_rgb)

        filtered_landmarks = [
            landmark_list
            for landmark_list in results
            if _is_large_enough(landmark_list.landmark, img_width, img_height)
        ]

        # Annotations are drawn in BGR for some reason, but we don't need to flip a zero-filled image at the start.
        empty = numpy.zeros_like(img_rgb)

        # Draw detected faces:
        for face_landmarks in filtered_landmarks:
            mp_drawing.draw_landmarks(
                empty,
                face_landmarks,
                connections=face_connection_spec.keys(),
                landmark_drawing_spec=None,
                connection_drawing_spec=face_connection_spec
            )
            draw_pupils(empty, face_landmarks, iris_landmark_spec, 2)

        # Flip BGR back to RGB.
        empty = reverse_channels(empty).copy()

        return empty


def generate_annotation(img_rgb, max_faces: int, min_confidence: float):
    if mp is None:
        raise ImportError("Mediapipe is required for the Mediapipe face annotator.")
    if hasattr(mp, "solutions"):
        return _generate_annotation_solutions(img_rgb, max_faces, min_confidence)
    return _generate_annotation_tasks(img_rgb, max_faces, min_confidence)