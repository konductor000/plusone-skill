silero_vad.onnx — Silero VAD 6.2.1 (MIT, SILERO-LICENSE.txt): режет звук на реплики.

spk/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx — отпечаток голоса для подписей «Участник 1, 2…».
3D-Speaker CAM++ (zh+en), лицензия Apache-2.0, ONNX из открытого выпуска sherpa-onnx:
https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
sha256 53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b, 28 МБ. Нужен пакет sherpa-onnx (2.0.3).
Без файла или пакета слушатель работает как раньше: подписи по каналам, причина — в `meet status` («голоса: выключено: …»).
Другой путь к модели — PLUSONE_DIAR_MODEL; выключить голоса — PLUSONE_DIAR=0.
