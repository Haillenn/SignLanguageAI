const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const charSpan = document.getElementById('char');
const suggSpan = document.getElementById('suggestions');
const clearBtn = document.getElementById('clearBtn');
const speakBtn = document.getElementById('speakBtn');
const sentenceSpan = document.getElementById('sentenceSpan');
let lastSuggestedWord = "";
let lastSuggestions = [];

clearBtn.addEventListener('click', () => {
  sentenceSpan.textContent = '';
  charSpan.textContent = 'chưa nhận được ký tự nào';

  // Gửi yêu cầu xóa trạng thái trong Flask
  fetch('/reset', { method: 'POST' })
    .then(res => res.json())
    .then(data => console.log("Trạng thái predictor đã reset:", data.status))
    .catch(err => console.error("Lỗi khi reset predictor:", err));
});


speakBtn.addEventListener('click', () => {
  const sentence = sentenceSpan.textContent.trim();
  if (sentence) {
    const utter = new SpeechSynthesisUtterance(sentence);
    utter.lang = 'vi-VN';
    speechSynthesis.speak(utter);
  }
});


navigator.mediaDevices.getUserMedia({ video: true })
  .then(stream => video.srcObject = stream);

video.addEventListener('play', () => {
  const ctx = canvas.getContext('2d');

  setInterval(() => {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Lật ảnh kiểu mirror
//    ctx.save();
//    ctx.scale(-1, 1);
//    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
//    ctx.restore();
ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataURL = canvas.toDataURL('image/jpeg');

    fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataURL })
    })
      .then(res => res.json())
      .then(data => {
        // Hiển thị ký tự
        charSpan.textContent = data.char || "chưa nhận được ký tự nào";
        sentenceSpan.textContent = data.sentence || "";

         const words = (data.sentence || "").trim().split(" ");
      const lastWord = words[words.length - 1] || "";

      // Nếu từ cuối khác lần trước => cập nhật gợi ý
      if (lastWord !== lastSuggestedWord && lastWord.length > 0) {
        lastSuggestedWord = lastWord;
        lastSuggestions = data.suggestions;

        suggSpan.innerHTML = "";
        lastSuggestions.forEach(word => {
          const span = document.createElement('span');
          span.className = 'suggestion';
          span.textContent = word;
          span.onclick = () => {
            charSpan.textContent = word;
          };
          suggSpan.appendChild(span);
        });
      }
    });
}, 1000);
});
