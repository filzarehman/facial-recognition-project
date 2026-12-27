
"use strict";

// ==================================================
// CONFIGURATION
// ==================================================

const API_URL = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

let webcamStream = null;
let webcamRunning = false;
let webcamRequestRunning = false;
let webcamSession = 0;

let recognitionPreviewURL = null;
let inputVideoURL = null;
let processedVideoURL = null;

// ==================================================
// API HELPERS
// ==================================================

async function apiRequest(endpoint, options = {}) {
    const response = await fetch(`${API_URL}${endpoint}`, options);

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
        throw new Error(
            data.detail || data.message || `Request failed (${response.status}).`
        );
    }

    return data;
}

function showResult(elementId, data) {
    const element = $(elementId);

    if (!element) return;

    element.textContent =
        typeof data === "string"
            ? data
            : JSON.stringify(data, null, 2);
}

function setApiStatus(connected) {
    const status = $("apiStatus");

    if (!status) return;

    status.textContent = connected
        ? "API Connected"
        : "API Disconnected";

    status.className = connected
        ? "status-pill connected"
        : "status-pill disconnected";
}

async function checkAPI() {
    try {
        await apiRequest("/health");
        setApiStatus(true);
    } catch (error) {
        setApiStatus(false);
        console.error("API connection error:", error);
    }
}

// ==================================================
// IMAGE RECOGNITION
// ==================================================

function initializeImageRecognition() {
    const imageInput = $("recognitionImage");
    const recognizeButton = $("recognizeBtn");

    if (imageInput) {
        imageInput.addEventListener("change", function () {
            const file = this.files[0];
            const preview = $("recognitionPreview");

            if (!preview) return;

            preview.replaceChildren();

            if (recognitionPreviewURL) {
                URL.revokeObjectURL(recognitionPreviewURL);
                recognitionPreviewURL = null;
            }

            if (!file) return;

            if (!file.type.startsWith("image/")) {
                showResult(
                    "recognitionResult",
                    "Please select a valid image."
                );
                return;
            }

            recognitionPreviewURL = URL.createObjectURL(file);

            const image = document.createElement("img");
            image.src = recognitionPreviewURL;
            image.alt = "Selected recognition image";

            preview.appendChild(image);
        });
    }

    if (recognizeButton) {
        recognizeButton.addEventListener("click", async function () {
            const file = imageInput?.files[0];

            if (!file) {
                showResult(
                    "recognitionResult",
                    "Please select an image first."
                );
                return;
            }

            this.disabled = true;

            showResult(
                "recognitionResult",
                "Recognizing face..."
            );

            try {
                const formData = new FormData();
                formData.append("file", file);

                const result = await apiRequest("/recognize", {
                    method: "POST",
                    body: formData
                });

                showResult("recognitionResult", result);

            } catch (error) {
                showResult(
                    "recognitionResult",
                    `Error: ${error.message}`
                );
            } finally {
                this.disabled = false;
            }
        });
    }
}

// ==================================================
// VIDEO RECOGNITION
// ==================================================

function initializeVideoRecognition() {
    const videoInput = $("recognitionVideo");
    const recognizeVideoButton = $("recognizeVideoBtn");

    if (!videoInput || !recognizeVideoButton) return;

    // Preview selected video
    videoInput.addEventListener("change", function () {
        const file = this.files[0];

        const previewVideo = $("inputVideoPreview");
        const outputSection = $("processedVideoSection");
        const outputVideo = $("processedVideo");
        const downloadButton = $("downloadVideoBtn");

        // Clear previous output
        if (processedVideoURL) {
            URL.revokeObjectURL(processedVideoURL);
            processedVideoURL = null;
        }

        if (outputVideo) {
            outputVideo.pause();
            outputVideo.removeAttribute("src");
            outputVideo.load();
        }

        if (outputSection) {
            outputSection.style.display = "none";
        }

        if (downloadButton) {
            downloadButton.removeAttribute("href");
        }

        // Clear previous input preview
        if (inputVideoURL) {
            URL.revokeObjectURL(inputVideoURL);
            inputVideoURL = null;
        }

        if (previewVideo) {
            previewVideo.pause();
            previewVideo.removeAttribute("src");
            previewVideo.load();
            previewVideo.style.display = "none";
        }

        if (!file) {
            showResult("videoStatus", "No video selected.");
            return;
        }

        const allowedExtensions = [
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm"
        ];

        const extension = file.name
            .slice(file.name.lastIndexOf("."))
            .toLowerCase();

        if (!allowedExtensions.includes(extension)) {
            videoInput.value = "";

            showResult(
                "videoStatus",
                "Unsupported video format. Use MP4, AVI, MOV, MKV, or WebM."
            );
            return;
        }

        const maxSize = 100 * 1024 * 1024;

        if (file.size > maxSize) {
            videoInput.value = "";

            showResult(
                "videoStatus",
                "Video is too large. Maximum allowed size is 100 MB."
            );
            return;
        }

        inputVideoURL = URL.createObjectURL(file);

        if (previewVideo) {
            previewVideo.src = inputVideoURL;
            previewVideo.style.display = "block";
        }

        showResult(
            "videoStatus",
            `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`
        );

        showResult(
            "videoResult",
            "Video is ready for recognition."
        );
    });

    // Process uploaded video
    recognizeVideoButton.addEventListener("click", async function () {
        const file = videoInput.files[0];
        const frameSkipInput = $("videoFrameSkip");

        const frameSkip = Number(frameSkipInput?.value);

        if (!file) {
            showResult(
                "videoResult",
                "Please select a video first."
            );
            return;
        }

        if (
            !Number.isInteger(frameSkip) ||
            frameSkip < 1 ||
            frameSkip > 30
        ) {
            showResult(
                "videoResult",
                "Frame skip must be an integer between 1 and 30."
            );
            return;
        }

        this.disabled = true;
        videoInput.disabled = true;

        showResult(
            "videoStatus",
            "Uploading and processing video. Please wait..."
        );

        showResult(
            "videoResult",
            "YOLO face detection and Siamese recognition are running..."
        );

        const formData = new FormData();

        formData.append("file", file);
        formData.append("frame_skip", String(frameSkip));

        try {
            const response = await fetch(
                `${API_URL}/recognize-video`,
                {
                    method: "POST",
                    body: formData
                }
            );

            if (!response.ok) {
                let errorMessage = `Request failed (${response.status}).`;

                try {
                    const errorData = await response.json();

                    errorMessage =
                        errorData.detail ||
                        errorData.message ||
                        errorMessage;
                } catch {
                    // Keep the default error message.
                }

                throw new Error(errorMessage);
            }

            // Get processed MP4 video
            const videoBlob = await response.blob();

            if (!videoBlob.size) {
                throw new Error("The server returned an empty video.");
            }

            if (processedVideoURL) {
                URL.revokeObjectURL(processedVideoURL);
            }

            processedVideoURL = URL.createObjectURL(videoBlob);

            const outputVideo = $("processedVideo");
            const outputSection = $("processedVideoSection");
            const downloadButton = $("downloadVideoBtn");

            if (!outputVideo || !outputSection || !downloadButton) {
                throw new Error("Video output elements are missing from HTML.");
            }

            outputVideo.src = processedVideoURL;

            downloadButton.href = processedVideoURL;
            downloadButton.download = "recognized_video.mp4";

            outputSection.style.display = "block";

            // Read processing information from backend headers
            const totalFrames =
                response.headers.get("x-total-frames") || "N/A";

            const processedFrames =
                response.headers.get("x-processed-frames") || "N/A";

            const actualFrameSkip =
                response.headers.get("x-frame-skip") || frameSkip;

            const originalFPS =
                response.headers.get("x-original-fps") || "N/A";

            const videoSizeMB =
                (videoBlob.size / (1024 * 1024)).toFixed(2);

            showResult(
                "videoStatus",
                "Video recognition completed successfully."
            );

            showResult(
                "videoResult",
                {
                    status: "Success",
                    original_video: file.name,
                    output_video: "recognized_video.mp4",
                    output_size: `${videoSizeMB} MB`,
                    total_frames: totalFrames,
                    processed_frames: processedFrames,
                    frame_skip: actualFrameSkip,
                    original_fps: originalFPS,
                    endpoint: "/recognize-video"
                }
            );

            // Scroll to output
            outputSection.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });

        } catch (error) {
            showResult(
                "videoStatus",
                "Video processing failed."
            );

            showResult(
                "videoResult",
                `Error: ${error.message}`
            );

            console.error("Video recognition error:", error);

        } finally {
            this.disabled = false;
            videoInput.disabled = false;
        }
    });
}

// ==================================================
// PERSON REGISTRATION
// ==================================================

function initializeRegistration() {
    const registerButton = $("registerBtn");

    if (!registerButton) return;

    registerButton.addEventListener("click", async function () {
        const name = $("personName")?.value.trim();
        const files = $("registrationImages")?.files;

        if (!name) {
            showResult(
                "registrationResult",
                "Please enter a person's name."
            );
            return;
        }

        if (!files || files.length === 0) {
            showResult(
                "registrationResult",
                "Please select reference images."
            );
            return;
        }

        this.disabled = true;

        showResult(
            "registrationResult",
            "Registering person..."
        );

        try {
            const formData = new FormData();

            formData.append("name", name);

            for (const file of files) {
                formData.append("files", file);
            }

            const result = await apiRequest("/register-batch", {
                method: "POST",
                body: formData
            });

            showResult("registrationResult", result);

        } catch (error) {
            showResult(
                "registrationResult",
                `Error: ${error.message}`
            );
        } finally {
            this.disabled = false;
        }
    });
}

// ==================================================
// FACE VERIFICATION
// ==================================================

function initializeVerification() {
    const verifyButton = $("verifyBtn");

    if (!verifyButton) return;

    verifyButton.addEventListener("click", async function () {
        const image1 = $("imageOne")?.files[0];
        const image2 = $("imageTwo")?.files[0];

        if (!image1 || !image2) {
            showResult(
                "verificationResult",
                "Please select both images."
            );
            return;
        }

        this.disabled = true;

        showResult(
            "verificationResult",
            "Comparing faces..."
        );

        try {
            const formData = new FormData();

            formData.append("image1", image1);
            formData.append("image2", image2);

            const result = await apiRequest("/verify", {
                method: "POST",
                body: formData
            });

            showResult("verificationResult", result);

        } catch (error) {
            showResult(
                "verificationResult",
                `Error: ${error.message}`
            );
        } finally {
            this.disabled = false;
        }
    });
}

// ==================================================
// REGISTERED DATABASE
// ==================================================

function initializeDatabase() {
    const databaseButton = $("databaseBtn");

    if (!databaseButton) return;

    databaseButton.addEventListener("click", async function () {
        this.disabled = true;

        showResult(
            "databaseResult",
            "Loading database..."
        );

        try {
            const result = await apiRequest("/database");

            showResult("databaseResult", result);

        } catch (error) {
            showResult(
                "databaseResult",
                `Error: ${error.message}`
            );
        } finally {
            this.disabled = false;
        }
    });
}

// ==================================================
// WEBCAM FRAME CAPTURE
// ==================================================

function captureVideoFrame(video) {
    if (
        !video ||
        video.videoWidth <= 0 ||
        video.videoHeight <= 0
    ) {
        throw new Error("Webcam frame is not ready.");
    }

    const canvas = document.createElement("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    if (!context) {
        throw new Error("Could not create canvas context.");
    }

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas;
}

function canvasToBlob(canvas) {
    return new Promise((resolve, reject) => {
        canvas.toBlob(
            blob => {
                if (blob) {
                    resolve(blob);
                } else {
                    reject(
                        new Error("Could not capture webcam frame.")
                    );
                }
            },
            "image/jpeg",
            0.85
        );
    });
}

async function recognizeFrame(canvas) {
    const blob = await canvasToBlob(canvas);

    const formData = new FormData();

    formData.append("file", blob, "frame.jpg");

    return await apiRequest("/recognize-frame", {
        method: "POST",
        body: formData
    });
}

function wait(milliseconds) {
    return new Promise(resolve => {
        setTimeout(resolve, milliseconds);
    });
}

// ==================================================
// DRAW FACE RECOGNITION RESULTS
// ==================================================

function drawRecognitionResults(
    displayCanvas,
    frameCanvas,
    result = { faces: [] }
) {
    if (
        !displayCanvas ||
        !frameCanvas ||
        !frameCanvas.width ||
        !frameCanvas.height
    ) {
        return;
    }

    displayCanvas.width = frameCanvas.width;
    displayCanvas.height = frameCanvas.height;

    const ctx = displayCanvas.getContext("2d");

    if (!ctx) return;

    ctx.drawImage(
        frameCanvas,
        0,
        0,
        displayCanvas.width,
        displayCanvas.height
    );

    const faces = Array.isArray(result.faces)
        ? result.faces
        : [];

    faces.forEach(face => {
        if (
            !Array.isArray(face.box) ||
            face.box.length !== 4
        ) {
            return;
        }

        const [x, y, width, height] = face.box;

        const recognized = face.recognized === true;

        const name = recognized
            ? String(face.name || "Unknown")
            : "Unknown";

        const distance = face.distance == null
            ? "N/A"
            : Number(face.distance).toFixed(3);

        const color = recognized
            ? "#20c56b"
            : "#ff4545";

        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(
            2,
            displayCanvas.width / 400
        );

        ctx.strokeRect(x, y, width, height);

        const lines = [
            `Name: ${name}`,
            `Distance: ${distance}`
        ];

        const fontSize = Math.max(
            14,
            displayCanvas.width / 55
        );

        const lineHeight = fontSize + 8;
        const padding = 8;

        ctx.font = `bold ${fontSize}px Arial`;

        const boxWidth = Math.max(
            ...lines.map(line => ctx.measureText(line).width)
        ) + padding * 2;

        const boxHeight =
            lines.length * lineHeight + padding * 2;

        const labelX = Math.max(
            0,
            Math.min(
                x,
                displayCanvas.width - boxWidth
            )
        );

        let labelY = y - boxHeight - 5;

        if (labelY < 0) {
            labelY = Math.min(
                y + height + 5,
                displayCanvas.height - boxHeight
            );
        }

        ctx.fillStyle = "rgba(0, 0, 0, 0.85)";

        ctx.fillRect(
            labelX,
            labelY,
            boxWidth,
            boxHeight
        );

        lines.forEach((line, index) => {
            ctx.fillStyle = index === 0 ? color : "#ffffff";

            ctx.fillText(
                line,
                labelX + padding,
                labelY + padding + (index + 1) * lineHeight - 4
            );
        });
    });
}

// ==================================================
// FORMAT RECOGNITION RESULTS
// ==================================================

function formatFrameResult(result) {
    if (
        !result ||
        !Array.isArray(result.faces) ||
        result.faces.length === 0
    ) {
        return "No faces detected in this frame.";
    }

    return result.faces.map((face, index) => {
        const recognized = face.recognized === true;

        const label = recognized
            ? face.name
            : "Unknown";

        const status = recognized
            ? "RECOGNIZED"
            : "NOT RECOGNIZED";

        const distance = face.distance == null
            ? "N/A"
            : Number(face.distance).toFixed(4);

        const secondBest = face.second_best_distance == null
            ? "N/A"
            : Number(face.second_best_distance).toFixed(4);

        const margin = face.margin == null
            ? "N/A"
            : Number(face.margin).toFixed(4);

        const threshold = face.threshold == null
            ? "N/A"
            : Number(face.threshold).toFixed(4);

        const marginThreshold =
            face.identity_margin_threshold == null
                ? "N/A"
                : Number(face.identity_margin_threshold).toFixed(4);

        return [
            `Face ${index + 1}`,
            `Status: ${status}`,
            `Identity: ${label}`,
            `Best Distance: ${distance}`,
            `Second Best Distance: ${secondBest}`,
            `Identity Margin: ${margin}`,
            `Distance Threshold: ${threshold}`,
            `Required Margin: ${marginThreshold}`,
            `Reason: ${face.reason || "No reason provided"}`
        ].join("\n");

    }).join("\n\n--------------------\n\n");
}

// ==================================================
// LIVE WEBCAM RECOGNITION
// ==================================================

function initializeWebcamRecognition() {
    const startButton = $("startWebcamBtn");
    const stopButton = $("stopWebcamBtn");

    if (!startButton || !stopButton) return;

    startButton.disabled = false;
    stopButton.disabled = true;

    startButton.addEventListener("click", startWebcam);
    stopButton.addEventListener("click", stopWebcam);
}

async function startWebcam() {
    if (webcamRunning) return;

    const startButton = $("startWebcamBtn");
    const stopButton = $("stopWebcamBtn");
    const video = $("webcamSource");
    const canvas = $("webcamCanvas");

    if (!video || !canvas) {
        showResult(
            "webcamStatus",
            "Webcam video or canvas element is missing from HTML."
        );
        return;
    }

    const currentSession = ++webcamSession;

    webcamRunning = true;

    startButton.disabled = true;
    stopButton.disabled = false;

    try {
        if (!navigator.mediaDevices?.getUserMedia) {
            throw new Error(
                "Camera access is unavailable. Use localhost or HTTPS."
            );
        }

        showResult(
            "webcamStatus",
            "Requesting camera access..."
        );

        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 }
            },
            audio: false
        });

        if (
            !webcamRunning ||
            currentSession !== webcamSession
        ) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }

        webcamStream = stream;
        video.srcObject = stream;

        await video.play();

        if (
            !webcamRunning ||
            currentSession !== webcamSession
        ) {
            return;
        }

        showResult(
            "webcamStatus",
            "Live webcam is running."
        );

        while (
            webcamRunning &&
            currentSession === webcamSession
        ) {
            if (
                video.readyState >= 2 &&
                video.videoWidth > 0 &&
                !webcamRequestRunning
            ) {
                const frame = captureVideoFrame(video);

                drawRecognitionResults(
                    canvas,
                    frame,
                    { faces: [] }
                );

                webcamRequestRunning = true;

                try {
                    const result = await recognizeFrame(frame);

                    if (
                        !webcamRunning ||
                        currentSession !== webcamSession
                    ) {
                        break;
                    }

                    drawRecognitionResults(
                        canvas,
                        frame,
                        result
                    );

                    showResult(
                        "webcamResult",
                        formatFrameResult(result)
                    );

                    const detectedCount =
                        Number(result.faces_detected) ||
                        (Array.isArray(result.faces)
                            ? result.faces.length
                            : 0);

                    showResult(
                        "webcamStatus",
                        `${detectedCount} face(s) detected in the latest processed frame.`
                    );

                } catch (error) {
                    if (
                        webcamRunning &&
                        currentSession === webcamSession
                    ) {
                        showResult(
                            "webcamStatus",
                            `Recognition error: ${error.message}`
                        );
                    }
                } finally {
                    webcamRequestRunning = false;
                }
            }

            await wait(200);
        }

    } catch (error) {
        if (currentSession === webcamSession) {
            showResult(
                "webcamStatus",
                `Webcam error: ${error.message}`
            );
        }

    } finally {
        if (currentSession === webcamSession) {
            stopWebcam();
        }
    }
}

function stopWebcam() {
    webcamRunning = false;
    webcamSession++;

    webcamRequestRunning = false;

    if (webcamStream) {
        webcamStream.getTracks().forEach(track => {
            track.stop();
        });

        webcamStream = null;
    }

    const video = $("webcamSource");

    if (video) {
        video.pause();
        video.srcObject = null;
    }

    const startButton = $("startWebcamBtn");
    const stopButton = $("stopWebcamBtn");

    if (startButton) {
        startButton.disabled = false;
    }

    if (stopButton) {
        stopButton.disabled = true;
    }

    showResult(
        "webcamStatus",
        "Webcam is stopped."
    );
}

// ==================================================
// STOP WEBCAM WHEN CHANGING TABS
// ==================================================

function initializeTabHandling() {
    document.querySelectorAll(
        '[data-bs-toggle="tab"]'
    ).forEach(tab => {
        tab.addEventListener("shown.bs.tab", event => {
            const target =
                event.target.getAttribute("data-bs-target");

            if (target !== "#webcamTab") {
                stopWebcam();
            }
        });
    });
}

// ==================================================
// CLEANUP
// ==================================================

function initializeCleanup() {
    window.addEventListener("beforeunload", () => {
        stopWebcam();

        if (recognitionPreviewURL) {
            URL.revokeObjectURL(recognitionPreviewURL);
            recognitionPreviewURL = null;
        }

        if (inputVideoURL) {
            URL.revokeObjectURL(inputVideoURL);
            inputVideoURL = null;
        }

        if (processedVideoURL) {
            URL.revokeObjectURL(processedVideoURL);
            processedVideoURL = null;
        }
    });
}

// ==================================================
// INITIALIZE APPLICATION
// ==================================================

function initializeApp() {
    initializeImageRecognition();
    initializeVideoRecognition();
    initializeRegistration();
    initializeVerification();
    initializeDatabase();

    initializeWebcamRecognition();

    initializeTabHandling();
    initializeCleanup();

    checkAPI();

    console.log(
        "Facial Recognition Application Initialized."
    );
}

if (document.readyState === "loading") {
    document.addEventListener(
        "DOMContentLoaded",
        initializeApp
    );
} else {
    initializeApp();
}
