import Foundation
import RecorderCore

let options = Options.parse(CommandLine.arguments)

#if os(macOS)
runRecorder(options)
#else
FileHandle.standardError.write("localrl-recorder only runs on macOS (built here for compile checks). Core library is portable.\n".data(using: .utf8)!)
exit(2)
#endif
