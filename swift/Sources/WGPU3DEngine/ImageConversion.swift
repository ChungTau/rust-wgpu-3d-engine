import Accelerate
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
        // vImage clears colour at alpha 0. Preserve the bytes the scalar conversion left alone.
        let kept = sourceMayCarryColourUnderZeroAlpha(image) ? colourUnderZeroAlpha(buffer) : []
        var imageBuffer = vImage_Buffer(data: buffer.baseAddress, height: vImagePixelCount(height),
                                        width: vImagePixelCount(width), rowBytes: rowBytes)
        guard vImageUnpremultiplyData_RGBA8888(&imageBuffer, &imageBuffer, vImage_Flags(kvImageNoFlags))
                == kvImageNoError else { return false }
        for (offset, word) in kept {
            buffer.storeBytes(of: word, toByteOffset: offset, as: UInt32.self)
        }
        return true
    }
    return drawn ? pixels : nil
}

private func sourceMayCarryColourUnderZeroAlpha(_ image: CGImage) -> Bool {
    switch image.alphaInfo {
    case .none, .noneSkipFirst, .noneSkipLast, .first, .last: return false
    default: return true
    }
}

private func colourUnderZeroAlpha(_ buffer: UnsafeMutableRawBufferPointer) -> [(Int, UInt32)] {
    var kept: [(Int, UInt32)] = []
    var offset = 0
    while offset < buffer.count {
        let word = buffer.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        // The drawn bytes are RGBA, so interpreting the word as little-endian puts alpha last.
        if word != 0 && UInt32(littleEndian: word) & 0xff00_0000 == 0 {
            kept.append((offset, word))
        }
        offset += MemoryLayout<UInt32>.size
    }
    return kept
}
