import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="Smart Image Analysis Studio",
    page_icon="🔬",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("🔬 Smart Image Analysis Studio")

st.write(
    "An interactive web application for image enhancement, "
    "analysis and edge detection using Python and OpenCV."
)

st.divider()


# ============================================================
# FUNCTIONS
# ============================================================

def convert_to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def adjust_brightness(image, value):
    matrix = np.ones(image.shape, dtype=np.uint8) * value
    return cv2.add(image, matrix)


def adjust_contrast(image, value):
    return cv2.convertScaleAbs(
        image,
        alpha=value,
        beta=0
    )


def resize_image(image, width):
    height, old_width = image.shape[:2]

    ratio = width / old_width
    new_height = int(height * ratio)

    return cv2.resize(
        image,
        (width, new_height)
    )


def rotate_image(image, angle):

    if angle == "90° Clockwise":
        return cv2.rotate(
            image,
            cv2.ROTATE_90_CLOCKWISE
        )

    elif angle == "90° Counterclockwise":
        return cv2.rotate(
            image,
            cv2.ROTATE_90_COUNTERCLOCKWISE
        )

    elif angle == "180°":
        return cv2.rotate(
            image,
            cv2.ROTATE_180
        )

    return image


def apply_processing(image, method):

    gray = convert_to_gray(image)

    if method == "Grayscale":
        return gray

    elif method == "Gaussian Blur":
        return cv2.GaussianBlur(
            gray,
            (7, 7),
            0
        )

    elif method == "Median Blur":
        return cv2.medianBlur(
            gray,
            5
        )

    elif method == "Sobel":

        x = cv2.Sobel(
            gray,
            cv2.CV_64F,
            1,
            0,
            ksize=3
        )

        y = cv2.Sobel(
            gray,
            cv2.CV_64F,
            0,
            1,
            ksize=3
        )

        magnitude = cv2.magnitude(
            np.float32(x),
            np.float32(y)
        )

        return cv2.convertScaleAbs(
            magnitude
        )

    elif method == "Laplacian":

        result = cv2.Laplacian(
            gray,
            cv2.CV_64F
        )

        return cv2.convertScaleAbs(
            result
        )

    elif method == "Canny":

        return cv2.Canny(
            gray,
            80,
            180
        )

    return image


def calculate_statistics(image):

    gray = convert_to_gray(image)

    return {
        "Minimum": int(np.min(gray)),
        "Maximum": int(np.max(gray)),
        "Average": round(float(np.mean(gray)), 2),
        "Standard Deviation": round(
            float(np.std(gray)),
            2
        )
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.write(
    "Upload an image and select an operation."
)

uploaded_file = st.sidebar.file_uploader(
    "📤 Upload Image",
    type=["jpg", "jpeg", "png"]
)


# ============================================================
# SESSION STATE
# ============================================================

if "result" not in st.session_state:
    st.session_state.result = None

if "operation" not in st.session_state:
    st.session_state.operation = "None"


# ============================================================
# MAIN APPLICATION
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Upload an image from the sidebar to begin."
    )

    st.markdown(
        """
        ### ✨ Available Features

        - 🎨 Brightness adjustment
        - 🌗 Contrast enhancement
        - 📐 Image resizing
        - 🔄 Image rotation
        - ⚫ Grayscale conversion
        - 🌫️ Noise reduction
        - 📐 Gradient detection
        - ✨ Canny edge detection
        - 📊 Image statistics
        - 📈 Histogram analysis
        """
    )

else:

    # Read uploaded image

    file_bytes = np.asarray(
        bytearray(
            uploaded_file.getvalue()
        ),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # ========================================================
    # IMAGE INFORMATION
    # ========================================================

    st.header("🖼️ Image Preview")

    left, right = st.columns(2)

    with left:

        st.subheader("Original")

        st.image(
            image,
            use_container_width=True
        )

    with right:

        if st.session_state.result is not None:

            st.subheader(
                st.session_state.operation
            )

            st.image(
                st.session_state.result,
                use_container_width=True
            )

        else:

            st.subheader("Processed Image")

            st.info(
                "Choose an operation from the controls below."
            )


    st.divider()


    # ========================================================
    # ENHANCEMENT SECTION
    # ========================================================

    st.header("🎨 Image Enhancement")

    col1, col2 = st.columns(2)

    with col1:

        brightness = st.slider(
            "☀️ Brightness",
            -100,
            100,
            0
        )

        if st.button(
            "Apply Brightness",
            use_container_width=True
        ):

            st.session_state.result = (
                adjust_brightness(
                    image,
                    brightness
                )
            )

            st.session_state.operation = (
                "Brightness Adjustment"
            )

            st.rerun()


    with col2:

        contrast = st.slider(
            "🌗 Contrast",
            0.5,
            3.0,
            1.0,
            0.1
        )

        if st.button(
            "Apply Contrast",
            use_container_width=True
        ):

            st.session_state.result = (
                adjust_contrast(
                    image,
                    contrast
                )
            )

            st.session_state.operation = (
                "Contrast Enhancement"
            )

            st.rerun()


    st.divider()


    # ========================================================
    # GEOMETRIC OPERATIONS
    # ========================================================

    st.header("📐 Image Transformation")

    col1, col2 = st.columns(2)

    with col1:

        width = st.number_input(
            "New Width",
            min_value=100,
            max_value=2000,
            value=500,
            step=50
        )

        if st.button(
            "Resize Image",
            use_container_width=True
        ):

            st.session_state.result = (
                resize_image(
                    image,
                    width
                )
            )

            st.session_state.operation = (
                "Image Resizing"
            )

            st.rerun()


    with col2:

        rotation = st.selectbox(
            "Select Rotation",
            [
                "90° Clockwise",
                "90° Counterclockwise",
                "180°"
            ]
        )

        if st.button(
            "Rotate Image",
            use_container_width=True
        ):

            st.session_state.result = (
                rotate_image(
                    image,
                    rotation
                )
            )

            st.session_state.operation = (
                "Image Rotation"
            )

            st.rerun()


    st.divider()


    # ========================================================
    # IMAGE PROCESSING
    # ========================================================

    st.header("🧪 Image Processing")

    method = st.selectbox(
        "Choose Processing Technique",
        [
            "Grayscale",
            "Gaussian Blur",
            "Median Blur",
            "Sobel",
            "Laplacian",
            "Canny"
        ]
    )

    if st.button(
        "🚀 Process Image",
        use_container_width=True
    ):

        st.session_state.result = (
            apply_processing(
                image,
                method
            )
        )

        st.session_state.operation = method

        st.rerun()


    st.divider()


    # ========================================================
    # IMAGE STATISTICS
    # ========================================================

    st.header("📊 Image Statistics")

    stats = calculate_statistics(image)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Minimum Pixel",
            stats["Minimum"]
        )

    with c2:
        st.metric(
            "Maximum Pixel",
            stats["Maximum"]
        )

    with c3:
        st.metric(
            "Average Pixel",
            stats["Average"]
        )

    with c4:
        st.metric(
            "Std Deviation",
            stats["Standard Deviation"]
        )


    # ========================================================
    # IMAGE DIMENSIONS
    # ========================================================

    height, width, channels = image.shape

    st.write(
        f"**Image Dimensions:** {width} × {height}"
    )

    st.write(
        f"**Color Channels:** {channels}"
    )


    st.divider()


    # ========================================================
    # HISTOGRAM
    # ========================================================

    st.header("📈 Pixel Intensity Histogram")

    gray_image = convert_to_gray(image)

    histogram = cv2.calcHist(
        [gray_image],
        [0],
        None,
        [256],
        [0, 256]
    )

    fig = plt.figure(
        figsize=(10, 4)
    )

    plt.plot(
        histogram
    )

    plt.xlabel(
        "Pixel Intensity"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Grayscale Histogram"
    )

    st.pyplot(
        fig
    )

    plt.close(fig)


    st.divider()


    # ========================================================
    # PIXEL SAMPLE
    # ========================================================

    st.header("🔢 Pixel Value Analysis")

    small_image = cv2.resize(
        gray_image,
        (12, 12)
    )

    st.dataframe(
        small_image,
        use_container_width=True
    )


    st.divider()


    # ========================================================
    # DOWNLOAD
    # ========================================================

    if st.session_state.result is not None:

        st.header("⬇️ Export Result")

        result = st.session_state.result

        if len(result.shape) == 2:

            save_image = result

        else:

            save_image = cv2.cvtColor(
                result,
                cv2.COLOR_RGB2BGR
            )

        success, encoded = cv2.imencode(
            ".png",
            save_image
        )

        if success:

            st.download_button(
                "⬇️ Download Processed Image",
                encoded.tobytes(),
                "image_result.png",
                "image/png",
                use_container_width=True
            )


    # ========================================================
    # RESET
    # ========================================================

    if st.button(
        "🔄 Clear Processing",
        use_container_width=True
    ):

        st.session_state.result = None

        st.session_state.operation = "None"

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Smart Image Analysis Studio | Python • Streamlit • OpenCV"
  )
