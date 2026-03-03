1. 手势识别（AR1）
2. 检测到摇手动作，触发上传事件
3. 上传后
   - vlm -> "Describe object in hand" -> text caption -> GroundingDINO(text caption) -> (text caption, bbox, feature)
   - GroundingDINO('object in hand') -> (bbox, feature)
4. 实时检测
   - GroudingDINO
   - feature matching