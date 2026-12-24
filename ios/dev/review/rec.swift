import CoreMediaIO
import AVFoundation
var prop = CMIOObjectPropertyAddress(mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyAllowScreenCaptureDevices), mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal), mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain))
var allow: UInt32 = 1
CMIOObjectSetPropertyData(CMIOObjectID(kCMIOObjectSystemObject), &prop, 0, nil, UInt32(MemoryLayout<UInt32>.size), &allow)
RunLoop.main.run(until: Date().addingTimeInterval(3))
let out = URL(fileURLWithPath: CommandLine.arguments[1])
guard let dev = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .muxed, position: .unspecified).devices.first(where: { !$0.localizedName.contains("Camera") }) else { print("no iPhone screen device"); exit(1) }
let session = AVCaptureSession()
let input = try AVCaptureDeviceInput(device: dev)
session.addInput(input)
let output = AVCaptureMovieFileOutput()
session.addOutput(output)
final class D: NSObject, AVCaptureFileOutputRecordingDelegate { func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo u: URL, from c: [AVCaptureConnection], error: Error?) { print("finished", error.map { "\($0)" } ?? "ok"); exit(0) } }
let d = D()
session.startRunning()
try? FileManager.default.removeItem(at: out)
output.startRecording(to: out, recordingDelegate: d)
print("recording from \(dev.localizedName) to \(out.path)"); fflush(stdout)
signal(SIGINT, SIG_IGN)
let src = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
src.setEventHandler { output.stopRecording() }
src.resume()
RunLoop.main.run()
