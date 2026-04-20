from django.db import models

class Alert(models.Model):
    alert_type = models.CharField(max_length=100)
    confidence = models.FloatField()
    timestamp = models.DateTimeField(auto_now_add=True)
    screenshot = models.CharField(max_length=200, blank=True)
    camera_id = models.CharField(max_length=50, default='cam1', blank=True)
    camera_name = models.CharField(max_length=100, default='Camera 1', blank=True)

    def __str__(self):
        return f"[{self.camera_id}] {self.alert_type} - {self.timestamp}"

    class Meta:
        ordering = ['-timestamp']