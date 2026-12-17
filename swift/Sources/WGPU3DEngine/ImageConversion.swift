import CoreGraphics
import Foundation

/// Converts an image to RGBA8 in the sRGB colour space: straight (not premultiplied) alpha,
/// rows top to bottom, 4 bytes per pixel, no row padding. Nil if the image is empty, its byte
/// count overflows `Int`, or it cannot be drawn.
///
/// Core Graphics only draws into premultiplied RGBA8 bitmaps, so the image is drawn premultiplied
/// and divided back afterwards; colours of translucent pixels lose a little precision.
func rgba8Pixels(of image: CGImage) -> Data? {
    let width = image.width
    let height = image.height
    guard width > 0, height > 0,
          let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    // Overflow-checked: `width` and `height` come from the image and are not bounded here.
    let (rowBytes, rowOverflow) = width.multipliedReportingOverflow(by: 4)
    guard !rowOverflow else { return nil }
    let (byteCount, totalOverflow) = rowBytes.multipliedReportingOverflow(by: height)
    guard !totalOverflow else { return nil }
    var pixels = Data(count: byteCount)
    let drawn = pixels.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) -> Bool in
        guard let context = CGContext(
            data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: rowBytes, space: space,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue)
        else { return false }
        context.interpolationQuality = .none
        context.setBlendMode(.copy)
        // The first row of a bitmap context's memory is the top of what is drawn.
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let bytes = buffer.bindMemory(to: UInt8.self)
        var index = 0
        while index < bytes.count {
            let alpha = bytes[index + 3]
            if alpha != 0 && alpha != 255 {
                for channel in 0..<3 {
                    let value = (UInt32(bytes[index + channel]) * 255 + UInt32(alpha) / 2)
                        / UInt32(alpha)
                    bytes[index + channel] = UInt8(min(value, 255))
                }
            }
            index += 4
        }
        return true
    }
    return drawn ? pixels : nil
}
