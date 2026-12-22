class Capture extends AudioWorkletProcessor {
  constructor() {super(); this.chunk = new Float32Array(Math.round(sampleRate*.04)); this.used=0}
  process(inputs) {
    const audio=inputs[0]?.[0]
    if(audio) for(const v of audio) {
      this.chunk[this.used++]=v
      if(this.used===this.chunk.length){this.port.postMessage(this.chunk);this.used=0}
    }
    return true
  }
}
registerProcessor('capture',Capture)
