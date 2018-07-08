/**
 * SensorChat - Browser inference with TF.js
 */

var model = null;
var classes = ['blocked_ramp', 'broken_sidewalk', 'clear_path'];
var IMG_SIZE = 224;

async function loadModel() {
    try {
        model = await tf.loadModel('model/model.json');
        document.getElementById('status').textContent = 'Model ready. Choose an image.';
        console.log('Model loaded');
    } catch (err) {
        document.getElementById('status').textContent = 'Error loading model.';
        console.error('Failed to load model:', err);
    }
}

function preprocessImage(imgElement) {
    return tf.tidy(function() {
        var tensor = tf.fromPixels(imgElement);
        var resized = tf.image.resizeBilinear(tensor, [IMG_SIZE, IMG_SIZE]);
        var normalized = resized.toFloat().div(tf.scalar(255.0));
        return normalized.expandDims(0);
    });
}

async function classify(imgElement) {
    if (!model) {
        alert('Model not loaded yet');
        return;
    }

    var tensor = preprocessImage(imgElement);
    var predictions = model.predict(tensor);
    var data = await predictions.data();
    tensor.dispose();
    predictions.dispose();

    var resultsEl = document.getElementById('results');
    var lines = [];
    for (var i = 0; i < classes.length; i++) {
        lines.push(classes[i] + ': ' + (data[i] * 100).toFixed(1) + '%');
    }
    resultsEl.textContent = lines.join(' | ');
}

document.getElementById('file-input').addEventListener('change', function(e) {
    var file = e.target.files[0];
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function(ev) {
        var preview = document.getElementById('preview');
        preview.src = ev.target.result;
        preview.onload = function() {
            classify(preview);
        };
    };
    reader.readAsDataURL(file);
});

loadModel();

// Drag and drop support
document.body.addEventListener('dragover', function(e) {
    e.preventDefault();
});
document.body.addEventListener('drop', function(e) {
    e.preventDefault();
    if (e.dataTransfer.files.length > 0) {
        var file = e.dataTransfer.files[0];
        if (file.type.startsWith('image/')) {
            var reader = new FileReader();
            reader.onload = function(ev) {
                var preview = document.getElementById('preview');
                preview.src = ev.target.result;
                preview.onload = function() {
                    classify(preview);
                };
            };
            reader.readAsDataURL(file);
        }
    }
});
