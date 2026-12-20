from sklearn.datasets import fetch_lfw_people

#function to load the LFW dataset
def load_lfw_dataset():
   lfw= fetch_lfw_people(
      data_home="data/raw",
      min_faces_per_person=10,
      resize=0.5,
      color=False
   )
   return lfw


if __name__ == "__main__":
    # Call the function.
    lfw = load_lfw_dataset()

    # Print image shape, image count, identity count,
    print("Images shape:", lfw.images.shape)
    print("Number of images:", len(lfw.images))
    print("Number of identities:", len(lfw.target_names))

    # image dimensions and sample identity names.
    print("Image dimensions:", lfw.images[0].shape)
    print("Identity names:", lfw.target_names[:10])