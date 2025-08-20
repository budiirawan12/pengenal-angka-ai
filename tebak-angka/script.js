const canvas = document.getElementById('canvas-gambar');
const ctx = canvas.getContext('2d');
const tombolPrediksi = document.getElementById('tombol-prediksi');
const tombolBersihkan = document.getElementById('tombol-bersihkan');
const hasilPrediksi = document.getElementById('hasil-prediksi');

let model;
let isDrawing = false;

// Setup canvas
ctx.strokeStyle = 'white';
ctx.lineWidth = 22;
ctx.lineCap = 'round';
ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);

function getPosition(e) {
  const rect = canvas.getBoundingClientRect();
  const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
  const y = (e.touches ? e.touches[0].clientY : e.clientY) - rect.top;
  return { x, y };
}

function startDrawing(e) {
  e.preventDefault();
  isDrawing = true;
  const { x, y } = getPosition(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
}

function stopDrawing(e) {
  e.preventDefault();
  isDrawing = false;
}

function draw(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const { x, y } = getPosition(e);
  ctx.lineTo(x, y);
  ctx.stroke();
}

// Event listener mouse & touch
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('touchstart', startDrawing, { passive: false });
canvas.addEventListener('touchend', stopDrawing, { passive: false });
canvas.addEventListener('touchmove', draw, { passive: false });

tombolBersihkan.addEventListener('click', () => {
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  hasilPrediksi.innerText = 'Hasil tebakan akan muncul di sini.';
});

async function predict() {
  if (!model) {
    hasilPrediksi.innerText = 'Model belum siap. Mohon tunggu.';
    return;
  }
  try {
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    let tensor = tf.browser.fromPixels(imageData, 1)
      .resizeNearestNeighbor([28, 28])
      .toFloat()
      .div(tf.scalar(255.0))
      .expandDims(0); // [1,28,28,1]

    const prediction = model.predict(tensor);
    const probabilities = await prediction.data();
    const predictedDigit = tf.argMax(probabilities).dataSync()[0];

    hasilPrediksi.innerText = `Saya tebak ini angka: ${predictedDigit}`;
  } catch (error) {
    console.error('Error during prediction:', error);
    hasilPrediksi.innerText = 'Gagal melakukan prediksi.';
  }
}

tombolPrediksi.addEventListener('click', predict);

async function loadModel() {
  try {
    hasilPrediksi.innerText = 'Memuat model AI...';
    // 🔥 Load langsung dari CDN resmi TensorFlow.js
    model = await tf.loadLayersModel('https://storage.googleapis.com/tfjs-models/tfjs/mnist/model.json');
    hasilPrediksi.innerText = 'Model siap. Silakan menggambar.';
  } catch (error) {
    console.error('Error loading model:', error);
    hasilPrediksi.innerText = 'Gagal memuat model AI.';
  }
}

loadModel();
