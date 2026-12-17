import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import XCTest
@testable import WGPU3DEngine

final class ImageConversionTests: XCTestCase {
    func testConversionMatchesTheReferenceByteForByte() throws {
        let srgb = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let displayP3 = try XCTUnwrap(CGColorSpace(name: CGColorSpace.displayP3))
        let pairs = colourAlphaPairs()
        let straight = try makeTestImage(256, 256, pixels: pairs, alpha: .last, space: srgb)
        let premultiplied = try makeTestImage(256, 256, pixels: pairs, alpha: .premultipliedLast, space: srgb)
        let opaque = try makeTestImage(256, 256, pixels: pairs, alpha: .noneSkipLast, space: srgb)
        let wideGamut = try makeTestImage(256, 256, pixels: pairs, alpha: .last, space: displayP3)
        let bgra = try makeTestImage(256, 256, pixels: pairs, alpha: .premultipliedFirst,
                                     byteOrder: .byteOrder32Little, space: srgb)
        let gray = try makeTestImage(3, 2, pixels: Data([0, 42, 255, 32, 190, 100]),
                                     alpha: .none, space: CGColorSpaceCreateDeviceGray(), bitsPerPixel: 8)
        let rgba16 = try makeTestImage(2, 1, pixels: Data([
            0x12, 0x34, 0x45, 0x67, 0x56, 0x78, 0x99, 0xBC,
            0x80, 0x00, 0x40, 0x00, 0x33, 0x33, 0xFF, 0xFF,
        ]), alpha: .premultipliedLast, byteOrder: .byteOrder16Big, space: srgb,
            bitsPerComponent: 16, bitsPerPixel: 64)
        let padding = Data([255, 0, 0, 128, 0, 255, 0, 16, 0, 0, 255, 0, 1, 2, 3, 4])
        let padded = try makeTestImage(3, 2, pixels: padding + Data(padding.reversed()), alpha: .last,
                                       space: srgb, bytesPerRow: 16)
        let twoColours = try makeTestImage(2, 1, pixels: Data([255, 0, 0, 255, 0, 0, 255, 255]),
                                           alpha: .noneSkipLast, space: srgb)
        let maskProvider = try XCTUnwrap(CGDataProvider(data: Data([255, 0]) as CFData))
        let mask = try XCTUnwrap(CGImage(maskWidth: 2, height: 1, bitsPerComponent: 8,
                                         bitsPerPixel: 8, bytesPerRow: 2, provider: maskProvider,
                                         decode: nil, shouldInterpolate: false))
        let masked = try XCTUnwrap(twoColours.masking(mask))
        let colourKeyed = try XCTUnwrap(twoColours.copy(maskingColorComponents: [255, 255, 0, 0, 0, 0]))

        var corpus = [
            ("straight, all colour and alpha pairs", straight),
            ("premultiplied, all colour and alpha pairs", premultiplied),
            ("opaque RGBX", opaque), ("little-endian BGRA", bgra), ("Display P3", wideGamut),
            ("device gray", gray), ("16-bit RGBA", rgba16), ("row padding", padded),
            ("masked", masked), ("colour keyed", colourKeyed),
            ("PNG", try imageIORoundTrip(straight, type: "public.png")),
            ("JPEG", try imageIORoundTrip(opaque, type: "public.jpeg")),
        ]
        for (width, height) in [(1, 1), (3, 5), (1, 4097)] {
            let image = try makeTestImage(width, height, pixels: Data(pairs.prefix(width * height * 4)),
                                          alpha: .premultipliedLast, space: srgb)
            corpus.append(("\(width) x \(height)", image))
        }
        // Check that these fixtures exercise the cases where dropping the redraw or the
        // zero-alpha restoration would change the output.
        let premultipliedReference = try XCTUnwrap(referenceRGBA8Pixels(of: premultiplied))
        XCTAssertEqual(premultipliedReference.prefix(4), Data([0, 255, 0x55, 0]))
        let unmaskedReference = try XCTUnwrap(referenceRGBA8Pixels(of: twoColours))
        XCTAssertNotEqual(try XCTUnwrap(referenceRGBA8Pixels(of: masked)), unmaskedReference)
        XCTAssertNotEqual(try XCTUnwrap(referenceRGBA8Pixels(of: colourKeyed)), unmaskedReference)

        for (name, image) in corpus {
            let expected = try XCTUnwrap(referenceRGBA8Pixels(of: image), name)
            XCTAssertEqual(rgba8Pixels(of: image), expected, name)
        }
    }

    func testVImageUnpremultiplyMatchesTheScalarFormula() {
        let original = colourAlphaPairs().dropFirst(256 * 4)
        var pixels = Data(original)
        let result = pixels.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            var buffer = vImage_Buffer(data: bytes.baseAddress, height: 255, width: 256, rowBytes: 256 * 4)
            return vImageUnpremultiplyData_RGBA8888(&buffer, &buffer, vImage_Flags(kvImageNoFlags))
        }
        XCTAssertEqual(result, kvImageNoError)

        var expected = Data(original)
        for offset in stride(from: 0, to: expected.count, by: 4) {
            let alpha = UInt32(expected[offset + 3])
            for channel in 0..<3 {
                let colour = UInt32(expected[offset + channel])
                expected[offset + channel] = UInt8(min((colour * 255 + alpha / 2) / alpha, 255))
            }
        }
        XCTAssertEqual(pixels, expected)
    }

    func testConversionTimeOpaque() throws {
        try measureConversionTime(alpha: .noneSkipLast)
    }

    func testConversionTimeStraightAlpha() throws {
        try measureConversionTime(alpha: .last)
    }

    func testConversionTimePremultiplied() throws {
        try measureConversionTime(alpha: .premultipliedLast)
    }

    private func measureConversionTime(alpha: CGImageAlphaInfo) throws {
        let srgb = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let tile = colourAlphaPairs(premultiplied: alpha == .premultipliedLast)
        var pixels = Data(capacity: 2048 * 2048 * 4)
        for _ in 0..<64 {
            pixels.append(tile)
        }
        let image = try makeTestImage(2048, 2048, pixels: pixels, alpha: alpha, space: srgb)
        _ = try XCTUnwrap(rgba8Pixels(of: image))
        measure {
            _ = rgba8Pixels(of: image)
        }
    }
}

/// A row per alpha and every possible value for each colour channel in that row.
private func colourAlphaPairs(premultiplied: Bool = false) -> Data {
    var pixels = Data(capacity: 256 * 256 * 4)
    for alpha in UInt16(0)...255 {
        for colour in UInt16(0)...255 {
            for channel in [colour, 255 - colour, colour ^ 0x55] {
                pixels.append(UInt8(premultiplied ? (channel * alpha + 127) / 255 : channel))
            }
            pixels.append(UInt8(alpha))
        }
    }
    return pixels
}

private func makeTestImage(_ width: Int, _ height: Int, pixels: Data, alpha: CGImageAlphaInfo,
                           byteOrder: CGBitmapInfo = .byteOrderDefault, space: CGColorSpace,
                           bitsPerComponent: Int = 8, bitsPerPixel: Int = 32,
                           bytesPerRow: Int? = nil) throws -> CGImage {
    let provider = try XCTUnwrap(CGDataProvider(data: pixels as CFData))
    return try XCTUnwrap(CGImage(
        width: width, height: height, bitsPerComponent: bitsPerComponent, bitsPerPixel: bitsPerPixel,
        bytesPerRow: bytesPerRow ?? width * bitsPerPixel / 8, space: space,
        bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue).union(byteOrder),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
}

private func imageIORoundTrip(_ image: CGImage, type: String) throws -> CGImage {
    let data = NSMutableData()
    let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, type as CFString, 1, nil))
    CGImageDestinationAddImage(destination, image, nil)
    XCTAssertTrue(CGImageDestinationFinalize(destination))
    let source = try XCTUnwrap(CGImageSourceCreateWithData(data, nil))
    return try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
}

// The original scalar conversion is the byte-for-byte oracle.
private func referenceRGBA8Pixels(of image: CGImage) -> Data? {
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
