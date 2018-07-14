/**
 * SensorChat - Browser-based Accessibility Scanner
 * Loads TF.js model, classifies images locally.
 */

var model = null;
var classes = ['blocked_ramp', 'broken_sidewalk', 'clear_path'];
var classLabels = {
    'blocked_ramp': 'Blocked Ramp - Obstruction detected',
    'broken_sidewalk': 'Broken Sidewalk - Damage detected',
    'clear_path': 'Clear Path - Accessible'
};
var IMG_SIZE = 224;

async function loadModel() {
    var statusEl = document.getElementById('status');
    statusEl.textContent = 'Loading model...';
    try {
        model = await tf.loadModel('model/model.json');
        statusEl.textContent = 'Model ready. Choose an image to scan.';
        console.log('Model loaded successfully');
    } catch (err) {
        statusEl.textContent = 'Error loading model. Check that model/ directory exists.';
        console.error('Model load error:', err);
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
    if (!model) { alert('Model not loaded yet.'); return; }
    var statusEl = document.getElementById('status');
    statusEl.textContent = 'Analyzing...';

    var tensor = preprocessImage(imgElement);
    var predictions = model.predict(tensor);
    var data = await predictions.data();
    tensor.dispose();
    predictions.dispose();

    showResults(data);
    statusEl.textContent = 'Done. Choose another image to scan again.';
}

function showResults(predictions) {
    var resultsEl = document.getElementById('results');
    resultsEl.style.display = 'block';

    var bestIdx = 0;
    var bestConf = 0;
    for (var i = 0; i < classes.length; i++) {
        var className = classes[i];
        var conf = predictions[i];
        document.getElementById('bar-' + className).style.width = (conf * 100).toFixed(1) + '%';
        document.getElementById('pct-' + className).textContent = (conf * 100).toFixed(1) + '%';
        if (conf > bestConf) { bestConf = conf; bestIdx = i; }
    }

    var bestResult = document.getElementById('best-result');
    bestResult.textContent = classLabels[classes[bestIdx]] + ' (' + (bestConf * 100).toFixed(1) + '%)';
    if (bestConf < 0.6) { bestResult.textContent += ' - Low confidence'; }
}

function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    var preview = document.getElementById('preview');
    var results = document.getElementById('results');
    var reader = new FileReader();
    reader.onload = function(e) {
        preview.src = e.target.result;
        preview.style.display = 'block';
        results.style.display = 'none';
        preview.onload = function() { classify(preview); };
    };
    reader.readAsDataURL(file);
}

// UI setup
document.addEventListener('DOMContentLoaded', function() {
    var dropZone = document.getElementById('drop-zone');
    var fileInput = document.getElementById('file-input');
    var uploadBtn = document.getElementById('upload-btn');

    var cameraBtn = document.getElementById('camera-btn');
    var cameraInput = document.getElementById('camera-input');
    uploadBtn.addEventListener('click', function(e) { e.stopPropagation(); fileInput.click(); });
    cameraBtn.addEventListener('click', function(e) { e.stopPropagation(); cameraInput.click(); });
    cameraInput.addEventListener('change', function(e) { handleFile(e.target.files[0]); });
    fileInput.addEventListener('change', function(e) { handleFile(e.target.files[0]); });

    dropZone.addEventListener('dragover', function(e) { e.preventDefault(); dropZone.style.background = 'rgba(233,69,96,0.2)'; });
    dropZone.addEventListener('dragleave', function() { dropZone.style.background = ''; });
    dropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        dropZone.style.background = '';
        if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
    });

    loadModel();
});
