import cv2
import os


def extract_frames(video_path, output_dir):

    # Create the output directory if it does not exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return

    frame_count = 0
    while True:
        ret, frame = cap.read()

        # Break the loop if there are no more frames to read
        if not ret:
            break

        # Format the filename with zero-padding (e.g., frame_0000.png)
        # This ensures the files are sorted correctly by file explorer and algorithms
        frame_filename = os.path.join(output_dir, f"frame_{frame_count:04d}.png")

        cv2.imwrite(frame_filename, frame)

        # Print progress every 10 frames
        if frame_count % 10 == 0:
            print(f"Saved: {frame_filename}")

        frame_count += 1

    cap.release()
    print(f"Extraction complete. {frame_count} frames saved to '{output_dir}'.")


if __name__ == "__main__":
    # Updated input video path and output directory
    input_video = "tact_video/recording3.mp4"
    output_frames_dir = "frames/recording3"

    print("Starting frame extraction...")
    extract_frames(input_video, output_frames_dir)