
import streamlit as st
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from inference import predict_waste


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WasteWise | AI Waste Classification",
    page_icon="♻️",
    layout="centered"
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("♻️ WasteWise")

st.subheader("AI-Powered Waste Classification System")

st.write(
    "Upload an image of a waste item to identify its category "
    "using our MobileNetV3-Large deep learning model."
)

st.divider()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG and WEBP"
)


if uploaded_file is not None:

    try:
        image_bytes = uploaded_file.getvalue()

        image = Image.open(BytesIO(image_bytes))
        image.load()
        image = image.convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Image selected for classification",
            use_container_width=True
        )

        st.caption(
            f"Image dimensions: {image.width} × {image.height} pixels"
        )

        st.divider()

        # --------------------------------------------------
        # PREDICTION
        # --------------------------------------------------

        if st.button(
            "Classify Waste",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                result = predict_waste(image)

            if result["success"]:

                st.success("Classification completed successfully!")

                st.subheader("Classification Result")

                st.metric(
                    label="Predicted Waste Category",
                    value=result["predicted_class"].replace("-", " ").title()
                )

                st.metric(
                    label="Model Confidence",
                    value=f'{result["confidence_percentage"]:.2f}%'
                )

                st.divider()

                st.subheader("Top 3 Predictions")

                for prediction in result["top_3_predictions"]:

                    category = prediction["class"].replace("-", " ").title()

                    confidence = prediction["confidence"] * 100

                    st.write(
                        f"**{category} — {confidence:.2f}%**"
                    )

                    st.progress(
                        float(prediction["confidence"])
                    )

                st.caption(
                    "Note: Model confidence is based on softmax "
                    "probabilities and is not a guarantee of correctness."
                )

            else:

                st.error(
                    f'Classification failed: {result["error"]}'
                )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        st.error(
            "Unable to process this image. "
            "Please upload a valid image file."
        )

else:

    st.info("Upload an image to begin waste classification.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "WasteWise | MobileNetV3-Large | Local CPU/GPU Inference"
)
