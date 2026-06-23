import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import customtkinter as ctk
from PIL import Image, ImageTk


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")



class ASLTranslatorApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("ASL Translator")
        self.geometry("1000x600")
        self.isCameraRunning = False 
        self.camera = None 

        self.model = joblib.load('sign_language_model.pkl')
        self.baseOptions = python.BaseOptions(model_asset_path='hand_landmarker.task')
        self.options = vision.HandLandmarkerOptions(base_options=self.baseOptions, num_hands=2)
        self.detector = vision.HandLandmarker.create_from_options(self.options)

        self.buildApp() 


    def buildApp(self):

        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.pack(side="left", fill="y")

        self.logoLabel = ctk.CTkLabel(self.sidebar, text="ASL AI Menu", font=ctk.CTkFont(size=20, weight="bold"))
        self.logoLabel.pack(pady=30, padx=30)

        self.startCameraButton = ctk.CTkButton(self.sidebar, text="Start Camera", command=self.startCamera, fg_color="green")
        self.startCameraButton.pack(pady=10, padx=20)

        self.stopCameraButton = ctk.CTkButton(self.sidebar, text="Stop Camera", command=self.stopCamera, fg_color="red")
        self.stopCameraButton.pack(pady=10, padx=20)

        self.quitButton = ctk.CTkButton(self.sidebar, text="Quit App", command=self.quitApp)
        self.quitButton.pack(pady=50, padx=20, side="bottom")


        self.cameraFrame = ctk.CTkFrame(self, corner_radius=20)
        self.cameraFrame.pack(side="right", fill="both", expand=True, padx=20, pady=20)

        self.videoLabel = ctk.CTkLabel(self.cameraFrame, text="Click Start Camera to begin translation")
        self.videoLabel.pack(expand=True)


    def startCamera(self):

        if(not self.isCameraRunning):
            self.camera = cv2.VideoCapture(0)
            self.isCameraRunning = True 
            self.updateVideo()

    def stopCamera(self):
        
        self.isCameraRunning = False 

        if(self.camera):
            self.camera.release()

        self.videoLabel.configure(image="", text="Camera stopped")

    def quitApp(self):
        
        self.stopCamera()
        self.destroy()


    def updateVideo(self):
        
        if(self.isCameraRunning and self.camera.isOpened()):
            ret, frame = self.camera.read()

            if(ret):
                frame = cv2.flip(frame, 1)
                height, width, _ = frame.shape
                
                rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mediaPipeImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbFrame)
                results = self.detector.detect(mediaPipeImage)

                if(results.hand_landmarks):
                    for handLandmarks in results.hand_landmarks:


                        xWrist = handLandmarks[0].x 
                        yWrist = handLandmarks[0].y 

                        modelFeatures = []

                        for landmark in handLandmarks:
                            modelFeatures.extend([landmark.x - xWrist, landmark.y - yWrist])

                        inputData = np.array(modelFeatures).reshape(1, -1)

                        prediction = self.model.predict(inputData)
                        translatedLetter = prediction[0]

                        cv2.putText(frame, f"Sign: {translatedLetter}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

                        handPoints = []
                        
                        for landmark in handLandmarks:
                            handPoints.append((int(landmark.x * width), int(landmark.y * height)))
                        
                        handConnections = [
                            (0, 1), (1, 2), (2, 3), (3, 4), 
                            (0, 5), (5, 6), (6, 7), (7, 8), 
                            (0, 9), (9, 10), (10, 11), (11, 12),
                            (0, 13), (13, 14), (14, 15), (15, 16), 
                            (0, 17), (17, 18), (18, 19), (19, 20),
                            (5, 9), (9, 13), (13, 17)  
                        ]    

                        for start, end in handConnections:
                            cv2.line(frame, handPoints[start], handPoints[end], (255, 0, 0), 2)
                        
                        for point in handPoints:
                            cv2.circle(frame, point, 4, (0, 255, 255), -1)


                frameRGBGUI = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                    
                img = Image.fromarray(frameRGBGUI)
                imgtk = ImageTk.PhotoImage(image=img)

                self.videoLabel.imgtk = imgtk
                self.videoLabel.configure(image=imgtk, text="")
                
            self.after(10, self.updateVideo)



if __name__ == "__main__":
    app = ASLTranslatorApp()
    app.mainloop()